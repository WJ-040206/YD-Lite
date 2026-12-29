# -*- coding: utf-8 -*-
"""MPDet26：YOLO26 基线 + MPDet 半监督创新（运动分支/双主干/MEM-Fusion/MPG 伪标签）。"""

from mpdet26.modules import (InputSplitter, MEMFusion26, ModalitySelector,  # noqa: F401
                             MotionMamba26, TriFrameMotion)
from mpdet26.parser import MPDet26Model, parse_model_mpdet  # noqa: F401
from mpdet26.losses import (WeightedDetectionLoss, WeightedE2ELoss,  # noqa: F401
                            memfusion_aux_loss, temporal_smooth_loss)
from mpdet26.teacher import (TeacherEMA, build_pseudo_targets,  # noqa: F401
                             find_adjacent_pairs, match_centers)
from mpdet26.pretrain import load_pretrained_backbones, set_backbone_frozen  # noqa: F401
