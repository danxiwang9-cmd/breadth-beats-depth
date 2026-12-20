# 提交清单｜信息搜索与人工智能 · 期末作业

本仓库是一篇按 ARIS（Auto-Research-In-Sleep）流程独立完成的英文论文的完整工程：
方法实现、全部实验脚本、逐请求原始结果、论文 LaTeX 源码、CVPR 2026 模板编译出的 PDF。

## 1. 论文

- 源码：`paper/`（CVPR 2026 官方 author kit，tag `CVPR2026-v1(latex)`）
- 编译产物：`paper/main.pdf`（正文 8 页 + 参考文献 1 页 + 附录 2 页）
- 标题：**Breadth Beats Depth: Budgeted Evidence Assembly for Memory-Augmented Agents**
- 提交前请改两处：
  1. `paper/main.tex` 第 30 行附近的 author 块，把
     `Anonymous Submission` / `(fill in name, ...)` 换成你的姓名、单位、邮箱；
  2. 若教务要求匿名评审，则保持现状不动。
- 重新编译：`cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`

## 2. 推到 GitHub（拿到可访问链接）

仓库已经 `git init` 并完成首个 commit。只需三步：

```bash
cd adaptive-evidence-retrieval

# 1) 在 GitHub 网页端新建一个空仓库（不要勾选 README / .gitignore），记下地址，例如
#    https://github.com/<你的用户名>/breadth-beats-depth.git

# 2) 关联并推送
git remote add origin https://github.com/<你的用户名>/breadth-beats-depth.git
git branch -M main
git push -u origin main
```

若开了两步验证，用 Personal Access Token 代替密码：
`https://<token>@github.com/<你的用户名>/breadth-beats-depth.git`

推送完成后把仓库地址填进作业提交框，并确认仓库是 public（助教要能访问）。

## 3. 作业要求对照

| 要求 | 本仓库对应 |
|---|---|
| 由 ARIS 构建的论文 | `docs/aris_pipeline.md` 记录七个阶段（idea → novelty check → pilot → 全量实验 → 写作 → 对抗评审 → 引用审计）；`reviews/round1_review.md` 是自我审稿 memo 与逐条处置 |
| 论文使用英文 | `paper/main.pdf` 全英文 |
| 论文 PDF 含完整实验结果 | 5 个 BEIR 集合 × 2 种 aspect 数 × 2 种冗余度 × 5 个预算 × 6 种方法 × 2 个检索器，全部数字由 `src/aer/make_tables.py` 从 `results/*.json` 生成，无手写数字 |
| 可访问的 GitHub 代码链接 | 见上面的推送步骤 |
| 参考 CVPR 2026 模板 | `paper/cvpr.sty`、`paper/main.tex`（`\def\confYear{2026}`）来自官方 tag |

## 4. 复现

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_beir.py --out data scifact nfcorpus arguana scidocs fiqa   # 约 180 MB
cd src
python -m aer.decomp --data ../data --out ../results --facts 2 3
python -m aer.decomp --retriever tfidf --data ../data --out ../results --facts 2 3 --datasets scifact nfcorpus scidocs
python -m aer.dedup_threshold --data ../data --out ../results --datasets scifact nfcorpus arguana scidocs
python -m aer.depth_matched --data ../data --out ../results
python -m aer.make_tables --results ../results --data ../data --tables ../paper/tables --figs ../paper/fig
```

只需 CPU、无 GPU、无 API key；全量约 25 分钟（2 核）。

## 5. 主要结论（供答辩/口述时用）

1. **深度没有余量**：单条查询的 5 槽证据包在 k=5→100 上召回几乎不变（ArguAna 反而从 0.432 掉到 0.336），逐查询难度预测 R² ≤ −0.01。
2. **广度有效但有条件**：两 aspect、m=3 时归一化召回 0.223→0.250（+12%）；SciFact +15%、FiQA +52%，在首阶段可达率只有 0.24/0.38 的集合上没有可测增益——论文把这个条件写成了可达上限分析。
3. **去重是一阶效应**：每个条目 3 份近重复副本时，拼接掉到 0.144，朴素广度 0.231，去重感知的 DAP 0.287（对拼接 +99%），并在全部五个集合上把冗余库恢复到干净库水平（误差 ≤0.002）。
4. **分配策略是二阶**：均匀分配与"知道真实相关篇数的 oracle"差距 ≤0.002。
