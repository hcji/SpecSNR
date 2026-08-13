# -*- coding: utf-8 -*-
"""
CASMI 三工具 (DeepMass / MetFrag / SIRIUS) 结果对比分析。

方法论参考 "D:\\MassSNR v0\\scripts\\run_casmi_benchmark.py":
  - 正确命中判定: InChIKey 前 14 位匹配（大小写不敏感）
  - 排名: 按 Structure Score 列降序，NaN 视为最差 (-inf)；正确命中不在候选列表时
    rank = n_candidates + 1
  - S³NR: mass_snr.weighted_sem_snr(gamma=2, alpha=10, snr_max=1000)，
    top-1 候选 vs 全部背景候选，Morgan 指纹 (radius=2, 2048 bits) Tanimoto 距离
  - Top-1 相似度: top-1 SMILES vs 真实 SMILES 的 Tanimoto（rank=1 时为 1.0）
  - 汇总: R@1/3/5/10、MeanRank、MedianRank、MeanSNR、MedianSNR、MeanSim

输入: data/CASMI/converted/{deepmass_1, metfrag_1, sirius_1}/challenge_N.csv
      每个 challenge 一个候选 CSV（deepmass_1: 499 / metfrag_1: 494 / sirius_1: 415 个）
真值: data/CASMI/all_casmi.mgf（499 个 CASMI2022 谱图，COMPOUND_NAME=challenge_N）

输出 (analysis/CASMI_InSilicon/):
  - casmi_tool_benchmark.csv      逐 challenge、三工具并排
  - casmi_tool_statistics.csv     汇总统计（全量 + 交集子集）
  - casmi_tool_report.txt         可读分析报告
  - _cache/                       中间解析缓存（可 --rebuild-cache 重建）
"""
import argparse
import csv
import multiprocessing
import os
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from mass_snr._core import weighted_sem_snr as _compute_snr
from mass_snr._fingerprint import smiles_to_fp

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
SNR_GAMMA = 2.0
SNR_ALPHA = 10.0
SNR_MAX = 1000.0

MGF_PATH = os.path.join(BASE_DIR, "data", "CASMI", "all_casmi.mgf")
CONVERTED_ROOT = os.path.join(BASE_DIR, "data", "CASMI", "converted")
ANALYSIS_DIR = os.path.join(BASE_DIR, "analysis", "CASMI_InSilicon")
CACHE_DIR = os.path.join(ANALYSIS_DIR, "_cache")

# 排名/SNR/输出得分列：三工具统一用 Structure Score
# （MetFrag 的 Formula Score 为空；SIRIUS 为 CSI:FingerID 分数，负值、越大越好）
TOOLS = [
    {"name": "DeepMass", "dir": "deepmass_1",
     "score_col": "Structure Score", "top1_col": "DeepMass_top1_structure_score"},
    {"name": "MetFrag",  "dir": "metfrag_1",
     "score_col": "Structure Score", "top1_col": "MetFrag_top1_structure_score"},
    {"name": "SIRIUS",   "dir": "sirius_1",
     "score_col": "Structure Score", "top1_col": "SIRIUS_top1_structure_score"},
]

CSV_NAME_RE = re.compile(r"^challenge_\d+\.csv$")
RANK_KS = (1, 3, 5, 10)


def k14(s):
    """InChIKey 前 14 位（连接层），兼容 14 位短键与完整键"""
    s = str(s).strip()
    if not s:
        return None
    return s.split("-")[0].upper()[:14]


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def parse_mgf_truth(path):
    """解析 CASMI 真值 MGF → {challenge_N: {smiles, inchikey, formula}}。
    峰表在分析中不需要，仅提取元数据字段。"""
    truth_map = {}
    cur = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == "BEGIN IONS":
                cur = {}
            elif s == "END IONS":
                if cur.get("name"):
                    truth_map[cur["name"]] = cur
            elif s.startswith("COMPOUND_NAME="):
                cur["name"] = s.split("=", 1)[1].strip()
            elif s.startswith("SMILES="):
                cur["smiles"] = s.split("=", 1)[1].strip()
            elif s.startswith("INCHIKEY="):
                cur["inchikey"] = s.split("=", 1)[1].strip()
            elif s.startswith("FORMULA="):
                cur["formula"] = s.split("=", 1)[1].strip()
    return truth_map


def parse_query_csv(path, score_col):
    """解析单个 challenge 候选 CSV，返回候选列表 [{smiles, inchikey, score}, ...]。
    score: 排名/SNR 用的分数列（三工具统一为 Structure Score）。
    跳过空 SMILES / 空 InChIKey 行（与参考脚本 parse_method_csv 语义一致）。"""
    candidates = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smiles = (row.get("CanonicalSMILES") or "").strip()
            inchikey = (row.get("InChIKey") or "").strip()
            if not smiles or not inchikey:
                continue
            v = (row.get(score_col) or "").strip()
            try:
                score = float(v)
            except (TypeError, ValueError):
                score = float("nan")
            candidates.append({"smiles": smiles, "inchikey": inchikey,
                               "score": score})
    return candidates


def load_tool(tool_cfg, force_rebuild=False):
    """加载某工具全部 challenge 候选结果，返回 {challenge_N: candidates, ...}。
    结果缓存为 pickle，避免重复读取数百个 CSV。"""
    name = tool_cfg["name"]
    cache_path = os.path.join(CACHE_DIR, f"candidates_casmi_{name}.pkl")
    if not force_rebuild and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        print(f"  [{name}] 从缓存加载: {len(data)} 个 challenge")
        return data

    tdir = os.path.join(CONVERTED_ROOT, tool_cfg["dir"])
    files = sorted(f for f in os.listdir(tdir) if CSV_NAME_RE.match(f))

    data = {}
    n_skip_old = 0
    t0 = time.time()
    for i, f in enumerate(files):
        qid = f[:-4]
        cands = parse_query_csv(os.path.join(tdir, f), tool_cfg["score_col"])
        if len(cands) == 0:
            n_skip_old += 1
            continue
        data[qid] = cands
        if (i + 1) % 2000 == 0:
            print(f"  [{name}] 已解析 {i + 1}/{len(files)} 个 challenge ({time.time() - t0:.0f}s)")
    print(f"  [{name}] 解析完成: {len(data)} 个 challenge 有候选"
          f"（{len(files)} 个文件，{n_skip_old} 个空候选被跳过），耗时 {time.time() - t0:.0f}s")

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(data, f, protocol=4)
    print(f"  [{name}] 缓存已保存: {cache_path}")
    return data


# ---------------------------------------------------------------------------
# 指纹（并行计算，打包为 Python int 节省内存）
# ---------------------------------------------------------------------------
def _fp_init():
    """Pool worker 初始化：预热 rdkit 导入。
    Windows spawn 下多进程同时首次导入 rdkit 的 C 扩展存在 DLL 加载竞争，
    预热 + 重试可避免部分 worker 持续 ImportError。"""
    import time as _t
    for _ in range(5):
        try:
            from rdkit import Chem  # noqa: F401
            return
        except Exception:
            _t.sleep(1)


def _fp_worker(smiles):
    """SMILES → 打包为 Python int 的 2048 位 Morgan 指纹；失败返回 None"""
    import time as _t
    for _attempt in range(3):
        try:
            arr = smiles_to_fp(smiles)  # int8 数组, 2048 位
            return smiles, int.from_bytes(
                np.packbits(arr.astype(np.uint8)).tobytes(), "little")
        except ImportError:
            _t.sleep(0.5)  # rdkit 导入竞争：短暂等待后重试
        except Exception:
            break
    return smiles, None


def build_fp_cache(all_smiles, n_workers):
    """对全部唯一 SMILES 并行计算 Morgan 指纹"""
    unique = sorted(set(sm for sm in all_smiles if sm))
    print(f"  唯一 SMILES 数: {len(unique)}，并行指纹计算 (workers={n_workers})...")
    fp_cache = {}
    t0 = time.time()
    with multiprocessing.Pool(n_workers, initializer=_fp_init) as pool:
        for i, (smiles, packed) in enumerate(
                pool.imap_unordered(_fp_worker, unique, chunksize=512)):
            fp_cache[smiles] = packed
            if (i + 1) % 200000 == 0:
                print(f"    指纹 {i + 1}/{len(unique)} ({time.time() - t0:.0f}s)")
    n_fail = sum(1 for v in fp_cache.values() if v is None)
    print(f"  指纹计算完成: {len(fp_cache) - n_fail} 成功 / {n_fail} 失败，"
          f"耗时 {time.time() - t0:.0f}s")
    return fp_cache


def tanimoto_int(a, b):
    """打包 int 指纹的 Tanimoto 相似度（与 np.dot 版结果一致）；缺失返回 None"""
    if a is None or b is None:
        return None
    inter = (a & b).bit_count()
    union = a.bit_count() + b.bit_count() - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 逐查询指标（镜像 run_casmi_benchmark.py 的计算）
# ---------------------------------------------------------------------------
def compute_tool_metrics(cands, fp_cache):
    """返回 {rankings, top1_idx, top1_smiles, top1_score, snr}
    排名/SNR 基于各工具配置的 score 列（c["score"]）。"""
    n = len(cands)
    scores = np.array([c["score"] for c in cands], dtype=np.float64)
    scores[np.isnan(scores)] = -np.inf  # NaN 视为最差

    sorted_order = np.argsort(-scores, kind="stable")
    # 稳定排序：score 并列时保留 CSV 原始顺序（即工具自身输出排名）。
    # SIRIUS 公式分数常大量并列，但结构分数较少并列；不稳定排序会打乱工具自身排序。
    rankings = np.zeros(n, dtype=int)
    for rank_pos, orig_idx in enumerate(sorted_order):
        rankings[orig_idx] = rank_pos + 1  # 1-based

    top1_idx = int(sorted_order[0])
    top1_smiles = cands[top1_idx]["smiles"]

    # ---- SNR: top-1 vs 全部背景候选 ----
    bg_mask = np.ones(n, dtype=bool)
    bg_mask[top1_idx] = False
    bg_scores = scores[bg_mask]
    top1_fp = fp_cache.get(top1_smiles)

    if top1_fp is not None and np.sum(bg_mask) > 0:
        bg_dists = np.zeros(np.sum(bg_mask), dtype=np.float64)
        for k, j in enumerate(np.where(bg_mask)[0]):
            fp_j = fp_cache.get(cands[j]["smiles"])
            if fp_j is not None:
                sim = tanimoto_int(top1_fp, fp_j)
                bg_dists[k] = 1.0 - sim
            else:
                # 回退: 用（归一化）分数的补数作为距离代理
                s_norm = max(0.0, min(1.0, float(scores[j])))
                bg_dists[k] = 1.0 - s_norm
    else:
        # 回退: 参考指纹缺失或无非背景候选 → 分数伪距离
        bg_dists = np.clip(1.0 - np.maximum(bg_scores, 0.0), 0.0, 1.0)

    snr = "N/A"
    if len(bg_scores) > 0 and np.any(np.isfinite(bg_scores)):
        finite_mask = np.isfinite(bg_scores)
        if np.sum(finite_mask) > 0:
            try:
                res = _compute_snr(
                    s_target=float(scores[top1_idx]),
                    background_scores=bg_scores[finite_mask],
                    background_distances=bg_dists[finite_mask],
                    gamma=SNR_GAMMA, alpha=SNR_ALPHA, snr_max=SNR_MAX,
                )
                snr = round(float(res["snr"]), 4)
            except Exception:
                snr = "N/A"

    return {"rankings": rankings, "top1_idx": top1_idx,
            "top1_smiles": top1_smiles,
            "top1_score": round(float(scores[top1_idx]), 6), "snr": snr}


# ---------------------------------------------------------------------------
# 汇总统计
# ---------------------------------------------------------------------------
def summarize_tool(query_ids, tool_data, truth_keys, fp_cache):
    """对给定查询集合计算某工具的汇总指标"""
    ranks, snrs, sims, n_cand = [], [], [], []
    n_queries = 0
    for qid in query_ids:
        cands = tool_data.get(qid)
        if not cands:
            continue
        n_queries += 1
        m = compute_tool_metrics(cands, fp_cache)
        n_cand.append(len(cands))

        tkey = truth_keys.get(qid)
        correct_idx = None
        if tkey:
            for i, c in enumerate(cands):
                if k14(c["inchikey"]) == tkey:
                    correct_idx = i
                    break
        if correct_idx is not None:
            rank = int(m["rankings"][correct_idx])
            ranks.append(rank)
            if rank == 1:
                sims.append(1.0)
            else:
                sim = tanimoto_int(fp_cache.get(m["top1_smiles"]),
                                   fp_cache.get(cands[correct_idx]["smiles"]))
                if sim is not None:
                    sims.append(round(sim, 6))
        else:
            ranks.append(len(cands) + 1)  # 未命中 → 排在全部候选之后
        if isinstance(m["snr"], float):
            snrs.append(m["snr"])

    ranks = np.array(ranks, dtype=np.float64)
    snrs = np.array(snrs, dtype=np.float64)
    sims = np.array(sims, dtype=np.float64)
    n_cand = np.array(n_cand, dtype=np.float64)
    n = len(ranks)

    def pct(k):
        return round(float(np.mean(ranks <= k)) * 100, 2) if n else None

    return {
        "n_queries": n_queries,
        "r1": pct(1), "r3": pct(3), "r5": pct(5), "r10": pct(10),
        "mean_rank": round(float(np.mean(ranks)), 2) if n else None,
        "median_rank": round(float(np.median(ranks)), 2) if n else None,
        "mean_snr": round(float(np.mean(snrs)), 2) if len(snrs) else None,
        "median_snr": round(float(np.median(snrs)), 2) if len(snrs) else None,
        "mean_sim": round(float(np.mean(sims)), 4) if len(sims) else None,
        "mean_n_cand": round(float(np.mean(n_cand)), 1) if len(n_cand) else None,
        "median_n_cand": int(np.median(n_cand)) if len(n_cand) else None,
    }


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def fmt_table_row(cells, widths):
    return "  " + "  ".join(str(c).rjust(w) if w > 0 else str(c).ljust(-w)
                            for c, w in zip(cells, widths))


def format_stats_table(stats, title):
    """按参考 print_summary 的格式输出统计表"""
    lines = [title, "-" * len(title)]
    widths = [-12, 8, 8, 8, 8, 10, 10, 10, 10, 10]  # 首列左对齐，其余右对齐
    lines.append(fmt_table_row(["Tool", "R@1", "R@3", "R@5", "R@10",
                                "MeanRank", "MedianRank", "MeanSNR", "MedianSNR", "MeanSim"],
                               widths))
    for tool in TOOLS:
        s = stats[tool["name"]]
        lines.append(fmt_table_row([
            tool["name"],
            f"{s['r1']}%", f"{s['r3']}%", f"{s['r5']}%", f"{s['r10']}%",
            s["mean_rank"], s["median_rank"], s["mean_snr"], s["median_snr"], s["mean_sim"],
        ], widths))
    return lines


def main():
    parser = argparse.ArgumentParser(description="CASMI 三工具对比分析")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="忽略 pickle 缓存，重新解析所有 challenge 候选 CSV")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1),
                        help="指纹并行计算进程数")
    args = parser.parse_args()

    t_all = time.time()
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    # ---- 1. 真值 ----
    print("=" * 78)
    print("CASMI 三工具 (DeepMass / MetFrag / SIRIUS) 对比分析")
    print("=" * 78)
    print(f"读取真值: {MGF_PATH}")
    truth = parse_mgf_truth(MGF_PATH)
    truth_map = {}
    for name, meta in truth.items():
        tkey = k14(meta.get("inchikey", ""))
        if tkey:
            truth_map[name] = {
                "smiles": meta.get("smiles", ""),
                "inchikey": tkey,
                "formula": meta.get("formula", ""),
            }
    print(f"  MGF 谱图: {len(truth)}（含有效 InChIKey: {len(truth_map)}）")

    # ---- 2. 加载三工具候选 ----
    print("加载工具候选结果...")
    tool_data = {}
    all_smiles = set()
    for tc in TOOLS:
        data = load_tool(tc, force_rebuild=args.rebuild_cache)
        tool_data[tc["name"]] = data
        for qid, cands in data.items():
            if qid in truth_map:
                all_smiles.add(truth_map[qid]["smiles"])
            all_smiles.update(c["smiles"] for c in cands)

    # ---- 3. 指纹 ----
    print("构建 Morgan 指纹...")
    fp_cache = build_fp_cache(all_smiles, args.workers)

    # ---- 4. 逐 challenge 指标 → benchmark CSV ----
    print("计算逐 challenge 指标...")
    common_ids = None
    for tc in TOOLS:
        ids = set(tool_data[tc["name"]].keys())
        common_ids = ids if common_ids is None else (common_ids & ids)
    print(f"  各工具 challenge 数: " + ", ".join(
        f"{tc['name']}={len(tool_data[tc['name']])}" for tc in TOOLS)
        + f" | 三工具交集: {len(common_ids)}")

    rows = []
    all_query_ids = set()
    for tc in TOOLS:
        all_query_ids |= set(tool_data[tc["name"]].keys())
    for qid in sorted(all_query_ids,
                      key=lambda x: int(x.replace("challenge_", ""))):
        t = truth_map.get(qid, {})
        row = {"identifier": qid,
               "smiles_true": t.get("smiles", ""),
               "inchikey_true": t.get("inchikey", ""),
               "formula_true": t.get("formula", "")}
        for tc in TOOLS:
            cands = tool_data[tc["name"]].get(qid)
            if not cands:
                for suffix in ("num_candidates", "rank", "snr",
                               "top1_smiles", "top1_similarity"):
                    row[f"{tc['name']}_{suffix}"] = ""
                row[tc["top1_col"]] = ""
                continue
            m = compute_tool_metrics(cands, fp_cache)
            tkey = t.get("inchikey")
            correct_idx = None
            if tkey:
                for i, c in enumerate(cands):
                    if k14(c["inchikey"]) == tkey:
                        correct_idx = i
                        break
            row[f"{tc['name']}_num_candidates"] = len(cands)
            row[f"{tc['name']}_rank"] = (int(m["rankings"][correct_idx])
                                         if correct_idx is not None
                                         else len(cands) + 1)
            row[f"{tc['name']}_snr"] = m["snr"]
            row[f"{tc['name']}_top1_smiles"] = m["top1_smiles"]
            if correct_idx is not None:
                if m["rankings"][correct_idx] == 1:
                    row[f"{tc['name']}_top1_similarity"] = 1.0
                else:
                    sim = tanimoto_int(fp_cache.get(m["top1_smiles"]),
                                       fp_cache.get(cands[correct_idx]["smiles"]))
                    row[f"{tc['name']}_top1_similarity"] = (
                        round(sim, 6) if sim is not None else "N/A")
            else:
                row[f"{tc['name']}_top1_similarity"] = "N/A"
            row[tc["top1_col"]] = m["top1_score"]
        rows.append(row)

    bench_cols = (["identifier", "smiles_true", "inchikey_true", "formula_true"] +
                  [f"{tc['name']}_{s}" for tc in TOOLS for s in
                   ("num_candidates", "rank", "snr", "top1_smiles",
                    "top1_similarity")] + [tc["top1_col"] for tc in TOOLS])
    bench_csv = os.path.join(ANALYSIS_DIR, "casmi_tool_benchmark.csv")
    with open(bench_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bench_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  逐 challenge 结果: {len(rows)} 行 → {bench_csv}")

    # ---- 5. 汇总统计（全量 + 交集） ----
    truth_keys = {qid: v["inchikey"] for qid, v in truth_map.items()}
    common_ids = {qid for qid in common_ids if qid in truth_map}
    all_ids = {qid for qid in all_query_ids if qid in truth_map}
    stats_all, stats_common = {}, {}
    for tc in TOOLS:
        name = tc["name"]
        stats_all[name] = summarize_tool(all_ids, tool_data[name], truth_keys, fp_cache)
        stats_common[name] = summarize_tool(common_ids, tool_data[name], truth_keys, fp_cache)

    # 统计 CSV
    stat_rows = []
    for subset, stats in (("all", stats_all), ("intersection", stats_common)):
        for tc in TOOLS:
            s = stats[tc["name"]]
            stat_rows.append({"tool": tc["name"], "subset": subset, **s})
    stat_csv = os.path.join(ANALYSIS_DIR, "casmi_tool_statistics.csv")
    pd.DataFrame(stat_rows).to_csv(stat_csv, index=False)
    print(f"  汇总统计 → {stat_csv}")

    # ---- 6. 报告 ----
    report = []
    def log(msg=""):
        print(msg)
        report.append(msg)

    log(f"CASMI 三工具对比分析报告")
    log(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')} | 总耗时: {time.time() - t_all:.0f}s")
    log(f"真值来源: {MGF_PATH} ({len(truth)} 个谱图)")
    log("")
    log("=" * 78)
    log("一、覆盖率")
    log("=" * 78)
    dm_total = len(tool_data["DeepMass"])
    log(f"  {'工具':<12s} {'有结果challenge':>12s} {'占DeepMass':>10s}")
    for tc in TOOLS:
        n = len(tool_data[tc["name"]])
        log(f"  {tc['name']:<12s} {n:>12d} {n / dm_total * 100:>9.1f}%")
    log(f"  三工具交集: {len(common_ids)} 个 challenge")
    expected = set(truth_map.keys())
    for tc in TOOLS:
        missing = sorted(expected - set(tool_data[tc["name"]].keys()),
                         key=lambda x: int(x.replace("challenge_", "")))
        if missing:
            shown = ", ".join(missing[:10]) + ("..." if len(missing) > 10 else "")
            log(f"  [注意] {tc['name']} 缺 {len(missing)} 个 challenge "
                f"(无候选 CSV 或空候选): {shown}")
    log("")
    log("二、全量统计（各工具全部有结果 challenge，未命中计为 rank=n+1）")
    for line in format_stats_table(stats_all, "  全量"):
        log(line)
    log("")
    log("三、交集子集统计（三工具均有结果的 challenge）")
    for line in format_stats_table(stats_common, f"  交集 ({len(common_ids)} challenge)"):
        log(line)
    log("")
    log("四、说明")
    log("  - 排名/SNR/输出得分列: 三工具统一用 Structure Score"
        "（MetFrag 的 Formula Score 为空；SIRIUS 为 CSI:FingerID 分数，负值、越大越好）")
    log("  - 排名并列时用稳定排序，保留 CSV 行序（工具自身输出顺序）")
    log("  - S³NR: mass_snr.weighted_sem_snr, gamma=2, alpha=10, snr_max=1000"
        "（恒为 top-1 候选 vs 其余全部背景候选）")
    log("  - R@k 分母为各工具在该子集上有结果的 challenge 数（未命中计入失败）")
    log("  - MeanSim 为 top-1 候选与真实结构的 Tanimoto 相似度（仅正确命中在候选列表时）")

    report_txt = os.path.join(ANALYSIS_DIR, "casmi_tool_report.txt")
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\n报告已保存: {report_txt}")
    print(f"全部完成，总耗时 {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
