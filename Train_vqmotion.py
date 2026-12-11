import os, argparse, shutil, copy, random
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import numpy as np
from torch.utils.data import DataLoader, Sampler
from os.path import join as pjoin
from configs.load_config import load_config
from SnapMogen_model.vq.rvq_model import HRVQVAE
from utils.fixseeds import *
from model import VQMotion
from VQMotion_trainer import VQMotionTrainer
from utils.get_opt import get_opt

class TaskRatioSampler(Sampler):
    def __init__(self, is_edit, num_samples, edit_ratio=0.5, replacement=True, is_extra=None, extra_share=0.0):
        self.is_edit = np.asarray(is_edit, dtype=np.int64)
        self.num_samples = int(num_samples)
        self.replacement = bool(replacement)
        self.n_edit = int(self.is_edit.sum())
        self.n_gen = int(len(self.is_edit) - self.n_edit)
        # 12-11 extra generation items (data.gen_extra_list) get `extra_share` of the generation draws
        self.is_extra = np.zeros_like(self.is_edit) if is_extra is None else np.asarray(is_extra, dtype=np.int64)
        self.n_extra = int(self.is_extra.sum())
        self.extra_share = float(extra_share) if self.n_extra > 0 else 0.0
        self.set_edit_ratio(edit_ratio)

    def set_edit_ratio(self, edit_ratio):
        self.edit_ratio = float(min(max(edit_ratio, 0.0), 1.0))

    def __iter__(self):
        if self.n_edit > 0 and self.n_gen > 0:
            weights = np.where(
                self.is_edit == 1,
                self.edit_ratio / self.n_edit,
                (1.0 - self.edit_ratio) / self.n_gen,
            )
            if self.n_extra > 0 and self.n_gen > self.n_extra:
                gen = (1.0 - self.edit_ratio)
                weights = np.where(self.is_extra == 1, gen * self.extra_share / self.n_extra, weights)
                weights = np.where((self.is_edit == 0) & (self.is_extra == 0),
                                   gen * (1.0 - self.extra_share) / (self.n_gen - self.n_extra), weights)
        else:
            weights = np.ones_like(self.is_edit, dtype=np.float64) / max(len(self.is_edit), 1)
        indices = torch.multinomial(
            torch.from_numpy(weights).double(),
            self.num_samples,
            replacement=self.replacement,
        )
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples


class LengthBucketBatchSampler(Sampler):
    """data.dynamic_length: batches of similar length. Indices come from `index_sampler` (for training a
    TaskRatioSampler, so the edit ratio still applies), are sorted by length within chunks of `bucket_batches`
    batches, and cut into batches of at most `batch_size` samples and `max_frames` padded frames; the batches are
    shuffled. Without an index sampler every item is used once (validation), in a fixed order."""

    def __init__(self, frames, batch_size, max_frames, index_sampler=None, multiple=32, bucket_batches=100, seed=0):
        self.frames = np.asarray(frames, dtype=np.int64)
        self.batch_size, self.max_frames, self.multiple = int(batch_size), int(max_frames), int(multiple)
        self.index_sampler = index_sampler
        self.bucket_batches = int(bucket_batches)
        self.rng = random.Random(seed)
        self.fixed = None if index_sampler is not None else self._group(np.arange(len(self.frames)))
        self.n_batches = len(self.fixed) if self.fixed is not None else len(self._group(self._indices()))

    @property
    def edit_ratio(self):
        return self.index_sampler.edit_ratio

    def set_edit_ratio(self, edit_ratio):
        self.index_sampler.set_edit_ratio(edit_ratio)

    def _indices(self):
        return np.asarray(list(iter(self.index_sampler)), dtype=np.int64)

    def _group(self, idx):
        batches = []
        chunk = self.batch_size * self.bucket_batches
        for start in range(0, len(idx), chunk):
            part = idx[start:start + chunk]
            part = part[np.argsort(self.frames[part], kind="stable")]
            cur, cur_max = [], 0
            for i in part:
                f = int(np.ceil(self.frames[i] / self.multiple) * self.multiple)
                new_max = max(cur_max, f)
                if cur and (len(cur) >= self.batch_size or new_max * (len(cur) + 1) > self.max_frames):
                    batches.append(cur)
                    cur, new_max = [], f
                cur.append(int(i))
                cur_max = new_max
            if cur:
                batches.append(cur)
        self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self.fixed if self.fixed is not None else self._group(self._indices())
        return iter(batches)

    def __len__(self):
        return self.n_batches


def copy_runtime_training_overrides(saved_cfg, runtime_cfg):
    if hasattr(runtime_cfg.training, "curriculum"):
        saved_cfg.training.curriculum = runtime_cfg.training.curriculum
    for key in (
        "max_epoch", "edit_sample_ratio", "m_drop", "source_cfg_drop_prob", "t_drop",
        "s_drop", "mask_lo", "mask_hi", "mask_schedule", "branch_lr_multiplier",
        "save_high_g2t_checkpoints", "high_g2t_threshold",
    ):
        if key in runtime_cfg.training:
            saved_cfg.training[key] = runtime_cfg.training[key]
    for key in (
        "weight_motion_text_InfoNCE", "weight_delta", "weight_latent", "weight_rank",
        "weight_null_gain", "weight_same_src",
        "null_gain_margin", "null_gain_topk", "null_gain_temp", "eval_null_gain_metric",
    ):
        if key in runtime_cfg.loss:
            saved_cfg.loss[key] = runtime_cfg.loss[key]
    for key in ("delta_beta", "use_source_control", "use_vq_delta"):
        if key in runtime_cfg.model:
            saved_cfg.model[key] = runtime_cfg.model[key]
    return saved_cfg


def build_task_split(split_file, out_file, task_type, motionfix_start_id=400000):
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(split_file, "r") as f:
        ids = [line.strip() for line in f if line.strip()]

    kept_ids = []
    for name in ids:
        raw = name[1:] if name.startswith("M") else name
        is_edit = raw.isdigit() and int(raw) >= motionfix_start_id
        if (task_type == "editing" and is_edit) or (task_type == "generation" and not is_edit):
            kept_ids.append(name)

    with open(out_file, "w") as f:
        f.write("\n".join(kept_ids))
    print(f"{task_type} split: {len(kept_ids)} / {len(ids)} -> {out_file}")
    return out_file


def load_vq_model(cfg, vq_path, device):
    vq_cfg = load_config(vq_path)
    vq_model = HRVQVAE(vq_cfg,
            vq_cfg.data.dim_pose,
            vq_cfg.model.down_t,
            vq_cfg.model.stride_t,
            vq_cfg.model.width,
            vq_cfg.model.depth,
            vq_cfg.model.dilation_growth_rate,
            vq_cfg.model.vq_act,
            vq_cfg.model.use_attn,
            vq_cfg.model.vq_norm)

    ckpt = torch.load(pjoin(vq_cfg.exp.root_ckpt_dir, vq_cfg.data.name, 'vq', vq_cfg.exp.name, 'model', cfg.vq_ckpt),
                      map_location=device, weights_only=True)
    model_key = 'vq_model' if 'vq_model' in ckpt else 'model'
    vq_model.load_state_dict(ckpt[model_key])
    for p in vq_model.parameters():
        p.requires_grad_(False)
    print(f'Loading VQ Model {vq_cfg.exp.name} from epoch {ckpt["ep"]}')
    vq_model.to(device)
    vq_model.eval()
    return vq_model, vq_cfg


def load_mean_std(cfg):
    candidates = [
        (pjoin(cfg.data.root_dir, 'meta_data', 'mean.npy'), pjoin(cfg.data.root_dir, 'meta_data', 'std.npy')),
        (pjoin(cfg.data.root_dir, 'HumanML3D', 'Mean.npy'), pjoin(cfg.data.root_dir, 'HumanML3D', 'Std.npy')),
        (pjoin(cfg.data.root_dir, 'HumanML3D', 'mean.npy'), pjoin(cfg.data.root_dir, 'HumanML3D', 'std.npy')),
        (pjoin(os.path.dirname(cfg.data.feat_dir), 'Mean.npy'), pjoin(os.path.dirname(cfg.data.feat_dir), 'Std.npy')),
        (pjoin(os.path.dirname(cfg.data.feat_dir), 'mean.npy'), pjoin(os.path.dirname(cfg.data.feat_dir), 'std.npy')),
    ]
    for mean_path, std_path in candidates:
        if os.path.exists(mean_path) and os.path.exists(std_path):
            return np.load(mean_path), np.load(std_path)
    raise FileNotFoundError("Cannot find mean/std normalization files for motion data.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                        type=str,
                        default="./configs/train_vqmotion_hml.yaml",
                        help='config file for VQMotion training')
    parser.add_argument('--OnGoing_model',
                        type=str,
                        default=None,
                        help='the path for continually training model, keep latest if is None')
    parser.add_argument('--gen_only',
                        action='store_true',
                        help='only use HML3D generation ids, skip MotionFix/edit ids')
    parser.add_argument('--max_epoch',
                        type=int,
                        default=None,
                        help='override max_epoch for quick diagnosis')
    parser.add_argument('--stage',
                        type=str,
                        default='source',
                        choices=['source', 'text'],
                        help='kept for old CLI; only source-stage training is active')
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.OnGoing_model is not None:
        cfg.exp.is_continue = True
    if args.max_epoch is not None:
        cfg.training.max_epoch = args.max_epoch
    if args.stage != 'source':
        print("stage=text is disabled; keep source-branch stage only")
        args.stage = 'source'
    stage_dirname = getattr(cfg.exp, "stage_dir", "VQMotion")
    cfg.exp.checkpoint_dir = pjoin(cfg.exp.root_ckpt_dir, cfg.data.name, stage_dirname)

    print("dataset: hml3d")
    print(f"gen_only: {args.gen_only}")
    print(f"max_epoch: {cfg.training.max_epoch}")
    print(f"text-motion InfoNCE weight: {float(cfg.loss.weight_motion_text_InfoNCE):.3f}")
    print(f"source control branch: {'enabled' if getattr(cfg.model, 'use_source_control', True) else 'disabled'}")
    print(f"VQ delta branch: {'enabled' if getattr(cfg.model, 'use_vq_delta', False) else 'disabled'}")

    if cfg.exp.is_continue:
        n_cfg = load_config(pjoin(cfg.exp.checkpoint_dir, os.path.basename(args.config)))
        n_cfg = copy_runtime_training_overrides(n_cfg, cfg)
        vq_cfg_path = pjoin(cfg.vq_cfg_dir, "configs", cfg.vq_name)
        n_cfg.exp.is_continue = True
        n_cfg.exp.device = cfg.exp.device
        n_cfg.exp.checkpoint_dir = cfg.exp.checkpoint_dir
        cfg = n_cfg
    else:
        vq_cfg_path = pjoin(cfg.vq_cfg_dir, "configs", cfg.vq_name)
        os.makedirs(cfg.exp.checkpoint_dir, exist_ok=True)
        shutil.copy(args.config, cfg.exp.checkpoint_dir)

    fixseed(cfg.exp.seed)

    if cfg.exp.device != 'cpu':
        torch.cuda.set_device(cfg.exp.device)
    if cfg.debug.open:
        torch.autograd.set_detect_anomaly(True)
    device = torch.device(cfg.exp.device)

    cfg.exp.model_dir = pjoin(cfg.exp.checkpoint_dir, 'model')
    cfg.exp.eval_dir = pjoin(cfg.exp.checkpoint_dir, 'animation')
    cfg.exp.log_dir = pjoin(cfg.exp.root_log_dir, cfg.data.name)
    os.makedirs(cfg.exp.model_dir, exist_ok=True)
    os.makedirs(cfg.exp.eval_dir, exist_ok=True)
    os.makedirs(cfg.exp.log_dir, exist_ok=True)

    mean, std = load_mean_std(cfg)
    vq_model, vq_cfg = load_vq_model(cfg, vq_cfg_path, device=device)
    cfg.vq = vq_cfg.quantizer
    cfg.vq.nb_code = vq_cfg.quantizer.nb_code

    from SnapMogen_model.evaluator.hml.t2m_eval_wrapper import EvaluatorModelWrapper

    dataset_opt_path = pjoin(cfg.exp.root_ckpt_dir, cfg.data.name, "Comp_v6_KLD005", "opt.txt")
    hml3d_opt = get_opt(dataset_opt_path, device)
    motionfix_start_id = getattr(cfg.data, "motionfix_start_id", 400000)
    train_split = pjoin(cfg.data.root_dir, "HumanML3D", 'train.txt')
    val_split   = pjoin(cfg.data.root_dir, "HumanML3D", 'val.txt')
    gen_eval_split = build_task_split(val_split, pjoin(cfg.exp.eval_dir, "val_generation_eval.txt"), "generation", motionfix_start_id)
    edit_eval_split = build_task_split(val_split, pjoin(cfg.exp.eval_dir, "val_editing_eval.txt"), "editing", motionfix_start_id)
    if args.gen_only:
        train_split = build_task_split(train_split, pjoin(cfg.exp.eval_dir, "train_generation_only.txt"), "generation", motionfix_start_id)
        val_split = build_task_split(val_split, pjoin(cfg.exp.eval_dir, "val_generation_only.txt"), "generation", motionfix_start_id)
        gen_eval_split = val_split
        edit_eval_split = val_split

    eval_wrapper = EvaluatorModelWrapper(hml3d_opt)
    edit_eval_wrapper = eval_wrapper
    if getattr(cfg.inference, "edit_eval_wrapper", "tmr") == "tmr":
        from evaluator.tmr_eval_wrapper import TMREvaluatorWrapper
        edit_eval_wrapper = TMREvaluatorWrapper(
            tmr_root=cfg.tmr.root,
            run_dir=cfg.tmr.run_dir,
            ckpt_name=getattr(cfg.tmr, "ckpt_name", "last"),
            device=device,
            mean=mean,
            std=std,
            input_is_normalized=getattr(cfg.tmr, "input_is_normalized", True)
        )

    vqmotion_model = VQMotion(
        cfg=cfg,
        device=device,
        full_length=cfg.data.max_motion_length // cfg.data.unit_length
    )
    if hasattr(vqmotion_model, "set_vq_quantizer") and hasattr(vq_model, "quantizer"):
        vqmotion_model.set_vq_quantizer(vq_model.quantizer)
    elif hasattr(vqmotion_model, "set_vq_codebook") and hasattr(vq_model, "quantizer") and hasattr(vq_model.quantizer, "codebook"):
        vqmotion_model.set_vq_codebook(vq_model.quantizer.codebook)
    pc_vq = sum(param.numel() for param in vqmotion_model.parameters())
    print(f"num of transformer parameter: {pc_vq / 1000} k")

    n_trainable = sum(p.numel() for p in vqmotion_model.parameters() if p.requires_grad)
    print(f"stage: {args.stage}, trainable parameter: {n_trainable / 1000} k")

    trainer = VQMotionTrainer(cfg, vq_model=vq_model, vqmotion_model=vqmotion_model, eval_wrapper=eval_wrapper,
                              edit_eval_wrapper=edit_eval_wrapper, device=device, resume_ckpt=args.OnGoing_model)

    from dataset.HumanML3D_dataset import HML3DMotionEditDataset, Text2MotionDatasetEval, collate_fn, make_collate_fn_dynamic
    from utils.word_vectorizer import WordVectorizer
    hml3d_opt.root_dir = cfg.data.root_dir
    hml3d_opt.max_motion_length = cfg.data.max_motion_length
    hml3d_opt.unit_length = cfg.data.unit_length
    hml3d_opt.motion_dir = pjoin(cfg.data.root_dir, "HumanML3D", "new_joint_vecs")
    hml3d_opt.joint_dir = pjoin(cfg.data.root_dir, "HumanML3D", "new_joints")
    hml3d_opt.text_dir = pjoin(cfg.data.root_dir, "HumanML3D", "texts")
    hml3d_opt.motionfix_start_id = getattr(cfg.data, "motionfix_start_id", 400000)
    dynamic = bool(getattr(cfg.data, "dynamic_length", False))
    hml3d_opt.dynamic_length = dynamic
    hml3d_opt.min_motion_length = int(getattr(cfg.data, "min_motion_length", 40))
    # text-to-motion evaluation keeps HumanML3D's fixed padding
    gen_opt = copy.copy(hml3d_opt)
    gen_opt.max_motion_length = int(getattr(cfg.data, "gen_max_motion_length", cfg.data.max_motion_length))
    w_vectorizer = WordVectorizer('./glove', 'our_vab')
    # 12-10 DTW-aligned source: data.warp_dir (warp_labels.py), training set only; val/test keep the linear alignment
    hml3d_opt.warp_dir = getattr(cfg.data, "warp_dir", None)
    # 12-11 target on the source's timeline (dataset/target_warp.py), training set only
    hml3d_opt.target_warp_dir = getattr(cfg.data, "target_warp_dir", None)
    hml3d_opt.target_warp_smooth = int(getattr(cfg.data, "target_warp_smooth", 9))
    assert not (hml3d_opt.warp_dir and hml3d_opt.target_warp_dir), "warp_dir and target_warp_dir are alternatives"
    # 12-11 extra generation data: single BONES-SEED clips with their captions (training set only)
    gen_extra_list = getattr(cfg.data, "gen_extra_list", None)
    hml3d_opt.gen_extra_min = int(getattr(cfg.data, "gen_extra_min", 40))
    hml3d_opt.gen_extra_max = int(getattr(cfg.data, "gen_extra_max", 400))
    train_dataset = HML3DMotionEditDataset(hml3d_opt, mean, std, train_split,
                                           use_warp=bool(hml3d_opt.warp_dir or hml3d_opt.target_warp_dir),
                                           gen_extra_list=gen_extra_list)
    if hml3d_opt.warp_dir:
        print(f"DTW-aligned source for training: {hml3d_opt.warp_dir}")
    if hml3d_opt.target_warp_dir:
        print(f"target on the source's timeline for training: {hml3d_opt.target_warp_dir}")
    # source reconstruction task: training items only (val keeps its real edits so best.tar is picked on editing)
    train_dataset.recon_prob = float(getattr(cfg.training, "recon_prob", 0.0))
    if train_dataset.recon_prob > 0:
        print(f"source reconstruction: {train_dataset.recon_prob:.2f} of edit training items")
    val_dataset   = HML3DMotionEditDataset(hml3d_opt, mean, std, val_split, w_vectorizer=w_vectorizer)
    edit_eval_dataset = HML3DMotionEditDataset(hml3d_opt, mean, std, edit_eval_split, w_vectorizer=w_vectorizer)
    gen_eval_dataset = Text2MotionDatasetEval(gen_opt, mean, std, gen_eval_split, w_vectorizer)

    pad_multiple = int(getattr(cfg.data, "pad_multiple", 32))
    loader_collate_fn = make_collate_fn_dynamic(pad_multiple) if dynamic else collate_fn
    max_frames = int(getattr(cfg.training, "max_frames_per_batch", cfg.training.batch_size * cfg.data.max_motion_length))

    # task mix, keep gen dominant for regularization
    is_edit = train_dataset.get_task_flags()
    n_edit, n_gen = int(is_edit.sum()), int(len(is_edit) - is_edit.sum())
    print(f"train samples: gen {n_gen}, edit {n_edit}")
    if n_edit > 0 and n_gen > 0:
        edit_ratio = float(getattr(cfg.training, "edit_sample_ratio", 0.5))
        edit_ratio = min(max(edit_ratio, 0.0), 1.0)
        print(f"task sample ratio: gen {1.0 - edit_ratio:.2f}, edit {edit_ratio:.2f}")
        is_extra = train_dataset.get_extra_flags()
        extra_share = float(getattr(cfg.data, "gen_extra_share", 0.5))
        # the epoch keeps its length without the extra items, so a run with them takes the same number of steps
        train_sampler = TaskRatioSampler(is_edit, num_samples=len(is_edit) - int(is_extra.sum()), edit_ratio=edit_ratio,
                                         replacement=True, is_extra=is_extra, extra_share=extra_share)
        if is_extra.sum() > 0:
            print(f"extra generation items: {int(is_extra.sum())}, {extra_share:.2f} of generation draws")
        if dynamic:
            frames = [train_dataset.item_frames(i) for i in range(len(train_dataset))]
            train_batches = LengthBucketBatchSampler(frames, cfg.training.batch_size, max_frames, index_sampler=train_sampler,
                                                     multiple=pad_multiple, seed=cfg.exp.seed)
            train_loader = DataLoader(train_dataset, batch_sampler=train_batches, num_workers=8, pin_memory=True, collate_fn=loader_collate_fn)
        else:
            train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, drop_last=True, num_workers=8, sampler=train_sampler, pin_memory=True, collate_fn=loader_collate_fn)
    else:
        train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, drop_last=True, num_workers=8, shuffle=True, pin_memory=True, collate_fn=loader_collate_fn)
    if dynamic:
        frames = [val_dataset.item_frames(i) for i in range(len(val_dataset))]
        val_batches = LengthBucketBatchSampler(frames, cfg.training.batch_size, max_frames, multiple=pad_multiple, seed=cfg.exp.seed)
        val_loader = DataLoader(val_dataset, batch_sampler=val_batches, num_workers=8, pin_memory=True, collate_fn=loader_collate_fn)
    else:
        val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size, drop_last=True, num_workers=8, shuffle=True, pin_memory=True, collate_fn=loader_collate_fn)
    # batch 32 = MotionFix batch-protocol pool for edit G2T/G2S retrieval
    eval_loader = DataLoader(edit_eval_dataset, batch_size=32, drop_last=False, num_workers=8, shuffle=False, pin_memory=True, collate_fn=loader_collate_fn)
    gen_eval_loader = DataLoader(gen_eval_dataset, batch_size=cfg.inference.matching_pool_size, drop_last=True, num_workers=8, shuffle=True, pin_memory=True, collate_fn=collate_fn)

    trainer.train(train_loader=train_loader, val_loader=val_loader, eval_loader=eval_loader, gen_eval_loader=gen_eval_loader)
