# Báo cáo LaTeX Nhóm 4 – Computer Vision Labs 01–05

## Cấu trúc thư mục (`docs/report/`)

- `report.tex` — file chính của tài liệu XeLaTeX dạng flow-based (`\section`, `\tableofcontents`, `\listoffigures`, `\listoftables`), tự động đánh số trang và nạp các chương từ `sections/`.
- `sections/` — các file nội dung theo từng chương:
  - `00_executive_summary.tex` — Executive Summary & Kiến trúc Ponytail Zero-Bloat (`src/common/`, `configs/`, `scripts/`, 148 tests).
  - `01_lab1.tex` – `05_lab5.tex` — Nội dung chi tiết, bảng biểu, hình ảnh và kiểm thử của Labs 1–5.
  - `06_conclusion.tex` — Kết luận chung.
  - `07_appendices.tex` — Phụ lục A–E cho toàn bộ các module, scripts, YAML configs và kiểm thử.
- `figures/` — **62 hình ảnh** (53 hình trích xuất từ bản PDF gốc + 9 hình/biểu đồ bổ sung từ `docs/assets/` và `LAB_05_REPORT.html`).
- `render_report.ipynb` — Notebook hỗ trợ biên dịch XeLaTeX và xem trước `report.pdf`.
- `original_reference.pdf` / `graphics_only.pdf` — Bản tham chiếu gốc.

## Cách biên dịch

Chạy trong thư mục `docs/report/` (chạy **hai lần** để cập nhật Mục lục, Danh mục hình/bảng và tham chiếu chéo):

```bash
cd docs/report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

**Yêu cầu:** XeLaTeX (TeX Live / MiKTeX hoặc Overleaf với trình biên dịch XeLaTeX), bộ font `DejaVu Serif`, `DejaVu Sans`, `DejaVu Sans Mono`, cùng các gói LaTeX tiêu chuẩn (`fontspec`, `geometry`, `graphicx`, `booktabs`, `longtable`, `tabularx`, `array`, `multirow`, `amsmath`, `amssymb`, `xcolor`, `float`, `caption`, `subcaption`, `fancyhdr`, `titlesec`, `listings`, `enumitem`, `hyperref`).
