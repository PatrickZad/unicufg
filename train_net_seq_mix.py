#!/usr/bin/env python
# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import json
import logging
import os
import sys

sys.path.append('.')

from fastreid.engine import default_argument_parser, default_setup, launch
from fastreid.utils.checkpoint import Checkpointer, PathManager

from ufgvc.config import get_cfg
from ufgvc.engine import SeqClasTrainer
from ufgvc.data.dataseqs import DATASEQ_REGISTRY

def main(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    dataseq_train=cfg.DATASETS.TRAIN_SEQUENCE
    dataseq_test=cfg.DATASETS.TEST_SEQUENCE
    train_tasks=DATASEQ_REGISTRY.get(dataseq_train)()
    test_tasks=DATASEQ_REGISTRY.get(dataseq_test)()
    cfg.N_EPISODE=len(train_tasks)

    assert cfg.N_EPISODE==len(cfg.CI_EPISODES)+len(cfg.DI_EPISODES), "Invalid CI_EPISODES or DI_EPISODES!"

    cfg.freeze()

    if args.eval_only:# TODO not fully tested
        cfg.defrost()
        cfg.DATASETS.TESTS=DATASEQ_REGISTRY.get(dataseq_test)()
        default_setup(cfg, args)
        
        cfg.MODEL.BACKBONE.PRETRAIN = False

        cfg.CURRENT_EPISODE=0

        model = SeqClasTrainer.build_model(cfg)

        Checkpointer(model).load(cfg.MODEL.WEIGHTS)  # load trained model

        cur_episode=model.cur_episode
        if len(train_tasks)==1: # NOTE for upper bound model
            cfg.DATASETS.TESTS=test_tasks
        else:
            cfg.DATASETS.TESTS=test_tasks[:i+1]
        cfg.CURRENT_EPISODE=cur_episode
        cfg.DATASETS.NAMES=(train_tasks[cur_episode],)
        cfg.freeze()
        try:
            output_dir = os.path.dirname(cfg.MODEL.WEIGHTS)
            path = os.path.join(output_dir, "idx2class.json")
            with PathManager.open(path, 'r') as f:
                idx2class = json.load(f)
            SeqClasTrainer.idx2class = idx2class
        except:
            logger = logging.getLogger("fastreid.fastclas")
            logger.info(f"Cannot find idx2class dict in {os.path.dirname(cfg.MODEL.WEIGHTS)}")

        res = SeqClasTrainer.test(cfg, model)
        return res
    n_episode=len(train_tasks)
    base_out_dir=cfg.OUTPUT_DIR
    base_lr=cfg.SOLVER.BASE_LR
    base_lr_min=cfg.SOLVER.ETA_MIN_LR
    base_peft_lr_factor=cfg.SOLVER.PEFT_LR_FACTOR
    for i in range(n_episode):
        cfg.defrost()
        
        if i >0:
            cfg.MODEL.WEIGHTS=os.path.join(cfg.OUTPUT_DIR,"model_final.pth")
            # NOTE clear previous loggers 
            for name in logging.root.manager.loggerDict:
                if "fastreid" in name or "ufgvc" in name:
                    lgr=logging.getLogger(name)
                    lgr.handlers.clear()
        cfg.DATASETS.NAMES=(train_tasks[i],)
        if len(train_tasks)==1: # NOTE for upper bound model
            cfg.DATASETS.TESTS=test_tasks
        else:
            cfg.DATASETS.TESTS=test_tasks[:i+1]
        cfg.OUTPUT_DIR=os.path.join(base_out_dir,"episode{}".format(i))
        cfg.CURRENT_EPISODE=i
        if len(train_tasks)==1: # NOTE for upper bound model
            cfg.TEST.USE_IDX2CLASS=True
        else:
            cfg.TEST.USE_IDX2CLASS=False
        cfg.CI_EPISODES=sorted(cfg.CI_EPISODES)
        cfg.DI_EPISODES=sorted(cfg.DI_EPISODES)
        if cfg.CURRENT_EPISODE in cfg.DI_EPISODES and cfg.CURRENT_EPISODE > cfg.DI_EPISODES[0]:
            cfg.SOLVER.BASE_LR=base_lr*cfg.SOLVER.DI_LR_FACTOR
            cfg.SOLVER.ETA_MIN_LR=base_lr_min*cfg.SOLVER.DI_LR_FACTOR
            cfg.SOLVER.PEFT_LR_FACTOR=cfg.SOLVER.DI_PEFT_LR_FACTOR
        else:
            cfg.SOLVER.BASE_LR=base_lr
            cfg.SOLVER.ETA_MIN_LR=base_lr_min
            cfg.SOLVER.PEFT_LR_FACTOR=base_peft_lr_factor
        cfg.freeze()
        default_setup(cfg, args)

        trainer = SeqClasTrainer(cfg)

        trainer.resume_or_load(resume=args.resume)
        trainer.train()
    return


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
