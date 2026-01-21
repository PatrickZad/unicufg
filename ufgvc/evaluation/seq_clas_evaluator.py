# encoding: utf-8

import copy
import itertools
import logging
import os
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import seaborn
import pandas
import io
import cv2

import torch

from fastreid.evaluation import ClasEvaluator
from fastreid.utils import comm
from fastreid.evaluation.clas_evaluator import accuracy

logger = logging.getLogger(__name__)

from matplotlib.pyplot import figure

figure(figsize=(6, 6), dpi=360)

class SeqClasEvaluator(ClasEvaluator):
    def __init__(self, cur_episode,cfg, output_dir):
        super().__init__(cfg, output_dir)
        self._predictions_task = []
        assert isinstance(cur_episode,int)
        self.cur_episode=torch.tensor([cur_episode]).to(self._cpu_device, torch.int32)
        self.vis_cls_logits=cfg.TEST.VIS_CLS_LOGITS
        self.vis_cls_kl=cfg.TEST.VIS_CLS_KL
        self.vis_cls_js=cfg.TEST.VIS_CLS_JS
        self.cls_logits={}

    def reset(self):
        super().reset()
        self._predictions_task = []
        self.cls_logits={}

    def process(self, inputs, outputs):
        pred_tids=outputs[0].to(self._cpu_device, torch.int32)
        pred_logits = outputs[1].to(self._cpu_device, torch.float32)
        labels = inputs["targets"].to(self._cpu_device)

        # measure accuracy
        acc1, = accuracy(pred_logits, labels, topk=(1,))
        num_correct_acc1 = acc1 * labels.size(0) / 100

        self._predictions.append({"num_correct": num_correct_acc1, "num_samples": labels.size(0)})

        num_correct = pred_tids.eq(self.cur_episode).sum()
        self._predictions_task.append({"num_correct": num_correct, "num_samples": labels.size(0)})

        # NOTE save for vis
        logits_prob=torch.softmax(pred_logits,dim=-1).numpy()
        labels=labels.numpy()
        for ci,ci_logits in  zip(labels,logits_prob):
            if ci in self.cls_logits:
                self.cls_logits[ci].append(ci_logits)
            else:
                self.cls_logits[ci]=[ci_logits]

    def evaluate(self):
        super().evaluate()
        if comm.get_world_size() > 1:
            comm.synchronize()
            predictions = comm.gather(self._predictions_task, dst=0)
            predictions = list(itertools.chain(*predictions))

            if not comm.is_main_process(): return {}

        else:
            predictions = self._predictions_task

        total_correct_num = 0
        total_samples = 0
        for prediction in predictions:
            total_correct_num += prediction["num_correct"]
            total_samples += prediction["num_samples"]

        acc1 = total_correct_num / total_samples * 100

        self._results["Acc@1_tclas"] = acc1
        self._results["metric_tclas"] = acc1

        # NOTE Save vis
        if self.vis_cls_logits:
            save_dir=os.path.join(self.cfg.OUTPUT_DIR,"vis_logits")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            for ci,ci_logits in self.cls_logits.items():
                fig = plt.figure()
                ax = fig.add_subplot(projection='3d')

                start = 0.0
                stop = 1.0
                number_of_lines= len(ci_logits)
                cm_subsection = np.linspace(start, stop, number_of_lines) 

                colors = [ cm.jet(x) for x in cm_subsection ]

                yticks = list(range(len(ci_logits)))
                for i,(c, k) in enumerate(zip(colors, yticks)):
                    # Generate the random data for the y=k 'layer'.
                    xs = np.arange(ci_logits[i].shape[0])
                    ys = ci_logits[i]

                    # You can provide either a single color or an array with the same length as
                    # xs and ys. To demonstrate this, we color the first bar of each set cyan.
                    cs = [c] * len(xs)
                    # cs[0] = 'c'

                    # Plot the bar graph given by xs and ys on the plane y=k with 80% opacity.
                    ax.bar(xs, ys, zs=k, zdir='y', color=cs, alpha=0.8)

                ax.set_xlabel('class')
                ax.set_ylabel('sample')
                ax.set_zlabel('logits')

                # On the y-axis let's only label the discrete values that we have data for.
                ax.set_yticks(yticks)
                plt.savefig(os.path.join(save_dir,f"{ci.item()}.png"),bbox_inches='tight')
                plt.close(fig)
        if self.vis_cls_kl:
            save_dir=os.path.join(self.cfg.OUTPUT_DIR,"vis_kls")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            for ci,ci_logits in self.cls_logits.items():
                pos_logits,neg_logits=[],[]
                for logits in ci_logits:
                    if np.argmax(logits)==ci.item():
                        pos_logits.append(logits)
                    else:
                        neg_logits.append(logits)
                labels=[f"pos_{i}" for i in range(len(pos_logits))]
                labels+=[f"neg_{i}" for i in range(len(neg_logits))]
                all_logits=np.stack(pos_logits+neg_logits,axis=0)
                all_logits_p=np.expand_dims(all_logits,axis=1)
                all_logits_q=np.expand_dims(all_logits,axis=0)
                kls=np.sum(all_logits_p*np.log(all_logits_p/all_logits_q),axis=-1)
                kls=pandas.DataFrame(kls,index=labels,columns=labels)

                fig = plt.figure()
                seaborn.heatmap(kls)#,fmt='0.2g',linewidths=.6,)
                plt.savefig(os.path.join(save_dir,f"{ci.item()}.png"),bbox_inches='tight')
                plt.close(fig)
        if self.vis_cls_js:
            save_dir=os.path.join(self.cfg.OUTPUT_DIR,"vis_jss")
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            for ci,ci_logits in self.cls_logits.items():
                pos_logits,neg_logits=[],[]
                for logits in ci_logits:
                    if np.argmax(logits)==ci.item():
                        pos_logits.append(logits)
                    else:
                        neg_logits.append(logits)
                labels=[f"pos_{i}" for i in range(len(pos_logits))]
                labels+=[f"neg_{i}" for i in range(len(neg_logits))]
                all_logits=np.stack(pos_logits+neg_logits,axis=0)
                all_logits_p=np.expand_dims(all_logits,axis=1)
                all_logits_q=np.expand_dims(all_logits,axis=0)
                all_logits_m=(all_logits_p+all_logits_q)/2
                jss=0.5*np.sum(all_logits_p*np.log(all_logits_p/all_logits_m),axis=-1)+0.5*np.sum(all_logits_q*np.log(all_logits_q/all_logits_m),axis=-1)
                jss=pandas.DataFrame(jss,index=labels,columns=labels)

                fig = plt.figure()
                seaborn.heatmap(jss,vmax=1.,vmin=0.)#,fmt='0.2g',linewidths=.6,)
                plt.savefig(os.path.join(save_dir,f"{ci.item()}.png"),bbox_inches='tight')
                plt.close(fig)
        return copy.deepcopy(self._results)
