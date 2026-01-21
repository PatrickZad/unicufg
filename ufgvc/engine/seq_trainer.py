# encoding: utf-8
import logging
import os
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Type, Union
import copy
import re

import torch
from torch.utils.data import DataLoader

from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.utils import comm
from fastclas import ClasTrainer
from fastreid.engine.hooks import PeriodicWriter,PeriodicCheckpointer
from fastreid.config import configurable
from fastreid.data.build import _test_loader_from_config,_train_loader_from_config,fast_batch_collator
from fastreid.data import samplers
from fastreid.solver.build import maybe_add_freeze_layer,maybe_add_gradient_clipping
from fastreid.evaluation import inference_on_dataset, print_csv_format
from fastreid.engine import CallbackHook
from fastreid.utils.events import TensorboardXWriter,get_event_storage, EventStorage


from ufgvc.evaluation import SeqClasEvaluator
from ufgvc.data import OffsetClasDataset
from ufgvc.data.transforms import build_transforms
from ufgvc.modeling.meta_arch import * # NOTE register models

_root = os.getenv("UFGVC_DATASETS", "Data")
logger = logging.getLogger(f"fastreid.{__name__}")

class SeqClasTrainer(ClasTrainer):
    
    @classmethod
    def build_optimizer(cls, cfg, model):
        return build_optimizer(cfg,model) # NOTE possibly torch2.5 is incompatible with continuous parameters

    @classmethod
    def build_train_loader(cls, cfg):
        """
        Returns:
            iterable
        It now calls :func:`fastreid.data.build_reid_train_loader`.
        Overwrite it if you'd like a different data loader.
        """
        logger = logging.getLogger("fastreid.clas_dataset")
        logger.info("Prepare training set")

        train_items = list()
        for d in cfg.DATASETS.NAMES:
            data = DATASET_REGISTRY.get(d)(root=_root)
            if comm.is_main_process():
                data.show_train()
            train_items.extend(data.train)
        transforms = build_transforms(cfg, is_train=True)
        if len(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES)==1 or cfg.CURRENT_EPISODE==0:
            label_offset=0
        else:
            label_offset=0
            prev_ci_episodes=sorted([ei for ei in cfg.CI_EPISODES if ei < cfg.CURRENT_EPISODE])
            prev_di_episodes=sorted([ei for ei in cfg.DI_EPISODES if ei < cfg.CURRENT_EPISODE])
            for pci in prev_ci_episodes:
                label_offset+=cfg.MODEL.HEADS.EPISODE_NUM_CLASSES[pci]
            if len(prev_di_episodes)>0:
                if cfg.CURRENT_EPISODE in cfg.DI_EPISODES:
                    first_di_epi=cfg.DI_EPISODES[0]
                    if first_di_epi==0:
                        label_offset=0
                    else:
                        #NOTE the first episode of DI is also a CI to prev CI episodes
                        label_offset=sum(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES[:first_di_epi])
                else:
                    first_di_epi=cfg.DI_EPISODES[0]
                    label_offset+=cfg.MODEL.HEADS.EPISODE_NUM_CLASSES[first_di_epi]

        train_set = OffsetClasDataset(label_offset,train_items, transforms)
        cls.idx2class = train_set.idx_to_class

        data_loader = build_ufgvc_train_loader(cfg, train_set=train_set)
        return data_loader

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """
        Returns:
            iterable
        It now calls :func:`fastreid.data.build_reid_test_loader`.
        Overwrite it if you'd like a different data loader.
        """
        data = DATASET_REGISTRY.get(dataset_name)(root=_root)
        if comm.is_main_process():
            data.show_test()
        transforms = build_transforms(cfg, is_train=False)

        cur_episode=cfg.DATASETS.TESTS.index(dataset_name)
        if len(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES)==1 or cur_episode==0:
            label_offset=0
        else:
            label_offset=0
            prev_ci_episodes=sorted([ei for ei in cfg.CI_EPISODES if ei < cur_episode])
            prev_di_episodes=sorted([ei for ei in cfg.DI_EPISODES if ei < cur_episode])
            for pci in prev_ci_episodes:
                label_offset+=cfg.MODEL.HEADS.EPISODE_NUM_CLASSES[pci]
            if len(prev_di_episodes)>0:
                if cur_episode in cfg.DI_EPISODES:
                    first_di_epi=cfg.DI_EPISODES[0]
                    if first_di_epi==0:
                        label_offset=0
                    else:
                        #NOTE the first episode of DI is also a CI to prev CI episodes
                        label_offset=sum(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES[:first_di_epi])
                else:
                    first_di_epi=cfg.DI_EPISODES[0]
                    label_offset+=cfg.MODEL.HEADS.EPISODE_NUM_CLASSES[first_di_epi]

        if cfg.TEST.USE_IDX2CLASS:
            test_set = OffsetClasDataset(label_offset,data.query, transforms, cls.idx2class)
        else:
            test_set = OffsetClasDataset(label_offset,data.query, transforms)
        data_loader, _ = build_ufgvc_test_loader(cfg, test_set=test_set)
        return data_loader
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_dir=None):
        data_loader = cls.build_test_loader(cfg, dataset_name)
        cur_episode=cfg.DATASETS.TESTS.index(dataset_name)
        return data_loader, SeqClasEvaluator(cur_episode,cfg, output_dir)



    @classmethod
    def test(cls, cfg, model):
        """
        Args:
            cfg (CfgNode):
            model (nn.Module):
        Returns:
            dict: a dict of result metrics
        """
        logger = logging.getLogger(__name__)

        results = OrderedDict()
        for idx, dataset_name in enumerate(cfg.DATASETS.TESTS):
            logger.info("Prepare testing set")
            try:
                data_loader, evaluator = cls.build_evaluator(cfg, dataset_name)
            except NotImplementedError:
                logger.warn(
                    "No evaluator found. implement its `build_evaluator` method."
                )
                results[dataset_name] = {}
                continue
            results_i = inference_on_dataset(model, data_loader, evaluator, flip_test=cfg.TEST.FLIP.ENABLED)
            results[dataset_name] = results_i

            if comm.is_main_process():
                assert isinstance(
                    results, dict
                ), "Evaluator must return a dict on the main process. Got {} instead.".format(
                    results
                )
                logger.info("Evaluation results for {} in csv format:".format(dataset_name))
                results_i['dataset'] = dataset_name
                print_csv_format(results_i)

        return results
    
    def build_writers(self):
        org_writers=super().build_writers()
        for wi in range(len(org_writers)):
            if isinstance(org_writers[wi],TensorboardXWriter):
                org_writers[wi]=TensorboardXWriteraAllowRepeat(self.cfg.OUTPUT_DIR)
        return org_writers
    def build_hooks(self):
        hooks=super().build_hooks()
        # if comm.is_main_process():
        #     for i in range(len(hooks)):
        #        if isinstance(hooks[i],PeriodicWriter):
        #            hooks[i]=PeriodicWriterWithoutLast(self.build_writers(), 200)
        # if comm.is_main_process():
        #      for i in range(len(hooks)):
        #         if isinstance(hooks[i],PeriodicCheckpointer):
        #             hooks[i]=PeriodicCheckpointerWithAfterTrain(self.checkpointer, self.cfg.SOLVER.CHECKPOINT_PERIOD)
        if comm.is_main_process():
            for i in range(len(hooks)):
                if isinstance(hooks[i],PeriodicWriter):
                    hooks[i]=PeriodicWriter(self.build_writers(), 20)
        # add CallbackHook
        if comm.get_world_size() > 1:
            func_b_train=lambda trainer : trainer.model.module.before_train()
            func_a_train=lambda trainer : trainer.model.module.after_train()
            func_b_epoch=lambda trainer : trainer.model.module.before_epoch()
            func_a_epoch=lambda trainer : trainer.model.module.after_epoch()
            func_b_step=lambda trainer : trainer.model.module.before_step()
            func_a_step=lambda trainer : trainer.model.module.after_step()
        else:
            func_b_train=lambda trainer : trainer.model.before_train()
            func_a_train=lambda trainer : trainer.model.after_train()
            func_b_epoch=lambda trainer : trainer.model.before_epoch()
            func_a_epoch=lambda trainer : trainer.model.after_epoch()
            func_b_step=lambda trainer : trainer.model.before_step()
            func_a_step=lambda trainer : trainer.model.after_step()
        hooks.insert(0,CallbackHook(before_train=func_b_train, after_train=func_a_train, before_epoch=func_b_epoch, after_epoch=func_a_epoch,before_step=func_b_step, after_step=func_a_step))
        return hooks

@configurable(from_config=_test_loader_from_config)
def build_ufgvc_test_loader(test_set, test_batch_size, num_query, num_workers=4):
    """
    Similar to `build_reid_train_loader`. This sampler coordinates all workers to produce
    the exact set of all samples
    This interface is experimental.

    Args:
        test_set:
        test_batch_size:
        num_query:
        num_workers:

    Returns:
        DataLoader: a torch DataLoader, that loads the given reid dataset, with
        the test-time transformation.

    Examples:
    ::
        data_loader = build_reid_test_loader(test_set, test_batch_size, num_query)
        # or, instantiate with a CfgNode:
        data_loader = build_reid_test_loader(cfg, "my_test")
    """

    mini_batch_size = test_batch_size // comm.get_world_size()
    data_sampler = samplers.InferenceSampler(len(test_set))
    batch_sampler = torch.utils.data.BatchSampler(data_sampler, mini_batch_size, False)
    test_loader = DataLoader(
        dataset=test_set,
        batch_sampler=batch_sampler,
        num_workers=num_workers,  # save some memory
        collate_fn=fast_batch_collator,
        pin_memory=True,
    )
    return test_loader, num_query

@configurable(from_config=_train_loader_from_config)
def build_ufgvc_train_loader(
        train_set, *, sampler=None, total_batch_size, num_workers=0,
):
    """
    Build a dataloader for object re-identification with some default features.
    This interface is experimental.

    Returns:
        torch.utils.data.DataLoader: a dataloader.
    """

    mini_batch_size = total_batch_size // comm.get_world_size()

    batch_sampler = torch.utils.data.sampler.BatchSampler(sampler, mini_batch_size, True)

    train_loader = DataLoader(
        dataset=train_set,
        num_workers=num_workers,
        batch_sampler=batch_sampler,
        collate_fn=fast_batch_collator,
        pin_memory=True,
    )

    return train_loader

class PeriodicWriterWithoutLast(PeriodicWriter):

    def after_step(self):
        if (self.trainer.iter + 1) % self._period == 0:
            """ NOTE this should be completed only in after_epoch in epoch-based trianing scheme
            or (
                    self.trainer.iter == self.trainer.max_iter - 1
            ):
            """
            for writer in self._writers:
                writer.write()

class TensorboardXWriteraAllowRepeat(TensorboardXWriter):
    """
    Write all scalars to a tensorboard file.
    """


    def write(self):
        storage = get_event_storage()
        new_last_write = self._last_write
        for k, (v, iter) in storage.latest_with_smoothing_hint(self._window_size).items():
            if iter >= self._last_write:
                self._writer.add_scalar(k, v, iter)
                new_last_write = max(new_last_write, iter)
        self._last_write = new_last_write

        # storage.put_{image,histogram} is only meant to be used by
        # tensorboard writer. So we access its internal fields directly from here.
        if len(storage._vis_data) >= 1:
            for img_name, img, step_num in storage._vis_data:
                self._writer.add_image(img_name, img, step_num)
            # Storage stores all image data and rely on this writer to clear them.
            # As a result it assumes only one writer will use its image data.
            # An alternative design is to let storage store limited recent
            # data (e.g. only the most recent image) that all writers can access.
            # In that case a writer may not see all image data if its period is long.
            storage.clear_images()

        if len(storage._histograms) >= 1:
            for params in storage._histograms:
                self._writer.add_histogram_raw(**params)
            storage.clear_histograms()

class PeriodicCheckpointerWithAfterTrain(PeriodicCheckpointer):
    # NOTE save final model in after_train
    def step(self, epoch: int, **kwargs: Any):
        """
        Perform the appropriate action at the given iteration.

        Args:
            epoch (int): the current epoch, ranged in [0, max_epoch-1].
            kwargs (Any): extra data to save, same as in
                :meth:`Checkpointer.save`.
        """
        epoch = int(epoch)
        additional_state = {"epoch": epoch}
        additional_state.update(kwargs)
        if (epoch + 1) % self.period == 0 and epoch < self.max_epoch - 1:
            if additional_state["metric"] > self.best_metric:
                self.checkpointer.save(
                    "model_best", **additional_state
                )
                self.best_metric = additional_state["metric"]
            # Put it behind best model save to make last checkpoint valid
            self.checkpointer.save(
                "model_{:04d}".format(epoch), **additional_state
            )
    def after_train(self):
        storage = get_event_storage()
        metric_dict = dict(
            metric=storage.latest()[self.metric_name][0] if self.metric_name in storage.latest() else -1
        )
        epoch=self.trainer.epoch
        additional_state = {"epoch": epoch}
        additional_state.update(metric_dict)
        if additional_state["metric"] > self.best_metric:
            self.checkpointer.save(
                    "model_best", **additional_state
                )
        self.checkpointer.save("model_final", **additional_state)


def build_optimizer(cfg, model,):
    params = get_default_optimizer_params(
        model,
        base_lr=cfg.SOLVER.BASE_LR,
        weight_decay=cfg.SOLVER.WEIGHT_DECAY,
        weight_decay_norm=cfg.SOLVER.WEIGHT_DECAY_NORM,
        bias_lr_factor=cfg.SOLVER.BIAS_LR_FACTOR,
        heads_lr_factor=cfg.SOLVER.HEADS_LR_FACTOR,
        peft_lr_factor=cfg.SOLVER.PEFT_LR_FACTOR,
        gate_lr_factor=cfg.SOLVER.GATE_LR_FACTOR,
        weight_decay_bias=cfg.SOLVER.WEIGHT_DECAY_BIAS,
        freeze_layers=cfg.MODEL.FREEZE_LAYERS if cfg.SOLVER.FREEZE_ITERS > 0 else [],
    )

    solver_opt = cfg.SOLVER.OPT
    if solver_opt == "SGD":
        return maybe_add_freeze_layer(
            cfg,
            maybe_add_gradient_clipping(cfg, torch.optim.SGD)
        )(
            params,
            momentum=cfg.SOLVER.MOMENTUM,
            nesterov=cfg.SOLVER.NESTEROV,
        ), params
    else:
        return maybe_add_freeze_layer(
            cfg,
            maybe_add_gradient_clipping(cfg, getattr(torch.optim, solver_opt))
        )(params), params

def get_default_optimizer_params(
        model: torch.nn.Module,
        base_lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
        weight_decay_norm: Optional[float] = None,
        bias_lr_factor: Optional[float] = 1.0,
        heads_lr_factor: Optional[float] = 1.0,
        peft_lr_factor: Optional[float] = 1.0,
        gate_lr_factor: Optional[float] = 1.0,
        weight_decay_bias: Optional[float] = None,
        overrides: Optional[Dict[str, Dict[str, float]]] = None,
        freeze_layers: Optional[list] = [],
):
    """
    Get default param list for optimizer, with support for a few types of
    overrides. If no overrides needed, this is equivalent to `model.parameters()`.
    Args:
        base_lr: lr for every group by default. Can be omitted to use the one in optimizer.
        weight_decay: weight decay for every group by default. Can be omitted to use the one
            in optimizer.
        weight_decay_norm: override weight decay for params in normalization layers
        bias_lr_factor: multiplier of lr for bias parameters.
        heads_lr_factor: multiplier of lr for model.head parameters.
        weight_decay_bias: override weight decay for bias parameters
        overrides: if not `None`, provides values for optimizer hyperparameters
            (LR, weight decay) for module parameters with a given name; e.g.
            ``{"embedding": {"lr": 0.01, "weight_decay": 0.1}}`` will set the LR and
            weight decay values for all module parameters named `embedding`.
        freeze_layers: layer names for freezing.
    For common detection models, ``weight_decay_norm`` is the only option
    needed to be set. ``bias_lr_factor,weight_decay_bias`` are legacy settings
    from Detectron1 that are not found useful.
    Example:
    ::
        torch.optim.SGD(get_default_optimizer_params(model, weight_decay_norm=0),
                       lr=0.01, weight_decay=1e-4, momentum=0.9)
    """
    if overrides is None:
        overrides = {}
    defaults = {}
    if base_lr is not None:
        defaults["lr"] = base_lr
    if weight_decay is not None:
        defaults["weight_decay"] = weight_decay
    bias_overrides = {}
    if bias_lr_factor is not None and bias_lr_factor != 1.0:
        # NOTE: unlike Detectron v1, we now by default make bias hyperparameters
        # exactly the same as regular weights.
        if base_lr is None:
            raise ValueError("bias_lr_factor requires base_lr")
        bias_overrides["lr"] = base_lr * bias_lr_factor
    if weight_decay_bias is not None:
        bias_overrides["weight_decay"] = weight_decay_bias
    if len(bias_overrides):
        if "bias" in overrides:
            raise ValueError("Conflicting overrides for 'bias'")
        overrides["bias"] = bias_overrides

    layer_names_pattern = [re.compile(name) for name in freeze_layers]

    norm_module_types = (
        torch.nn.BatchNorm1d,
        torch.nn.BatchNorm2d,
        torch.nn.BatchNorm3d,
        torch.nn.SyncBatchNorm,
        # NaiveSyncBatchNorm inherits from BatchNorm2d
        torch.nn.GroupNorm,
        torch.nn.InstanceNorm1d,
        torch.nn.InstanceNorm2d,
        torch.nn.InstanceNorm3d,
        torch.nn.LayerNorm,
        torch.nn.LocalResponseNorm,
    )
    params: List[Dict[str, Any]] = []
    memo: Set[torch.nn.parameter.Parameter] = set()
    learnable_params=[]
    for module_name, module in model.named_modules():
        for module_param_name, value in module.named_parameters(recurse=False):
            if not value.requires_grad:
                continue
            # Avoid duplicating parameters
            if value in memo:
                continue
            memo.add(value)

            hyperparams = copy.copy(defaults)
            if isinstance(module, norm_module_types) and weight_decay_norm is not None:
                hyperparams["weight_decay"] = weight_decay_norm
            hyperparams.update(overrides.get(module_param_name, {}))
            if module_name.split('.')[0] == "heads" and (heads_lr_factor is not None and heads_lr_factor != 1.0):
                hyperparams["lr"] = hyperparams.get("lr", base_lr) * heads_lr_factor
            if module_name.startswith("peft") and (peft_lr_factor is not None and peft_lr_factor != 1.0):
                hyperparams["lr"] = hyperparams.get("lr", base_lr) * peft_lr_factor
            if module_name.startswith("gate_layer") and (gate_lr_factor is not None and gate_lr_factor != 1.0):
                hyperparams["lr"] = hyperparams.get("lr", base_lr) * gate_lr_factor
            name = module_name + '.' + module_param_name
            freeze_status = "normal"
            # Search freeze layer names, it must match from beginning, so use `match` not `search`
            for pattern in layer_names_pattern:
                if pattern.match(name) is not None:
                    freeze_status = "freeze"
                    break
            learnable_params.append(name)
            params.append({"freeze_status": freeze_status, "params": [value], **hyperparams})
    logger.info(f"Learnable parameters:{learnable_params}")
    return params