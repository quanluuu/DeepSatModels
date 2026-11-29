# Spec: urd-report

Báo cáo tổng kết URD cho DeepSatModels. Yêu cầu của giảng viên (bảng, 2026-11-29):

- Bốn phần: Phân tích, Thiết kế, Xây dựng, Triển khai.
- Trên 200 trang. Nộp PDF.
- Không có trang trắng.
- Không kéo giãn hình ảnh.
- Có hình là phải có mô tả.
- Code phải đặt đúng format.
- Các chương bố cục đồng đều.
- Thiết kế đồng nhất với sản phẩm.
- Phụ lục đính kèm link: GitHub, sản phẩm, design, data.

## Objective

Một file PDF tiếng Việt, `docs/report/URD_DeepSatModels.pdf`, tổng kết toàn bộ dự án: bài toán phân loại cây trồng từ chuỗi ảnh Sentinel-2 (PASTIS24), model TSViT / TSViT_DINOv3, API suy luận, demo Streamlit, container, CI/CD, kiểm thử và tấn công. Nội dung lấy từ các SPEC, plan, mã nguồn, log huấn luyện và bằng chứng kiểm thử có sẵn trong repo. Không có số ví dụ, không có văn bản độn.

Người đọc: giảng viên chấm báo cáo.

## Acceptance criteria

1. Cấu trúc, theo thứ tự:
   1. Bìa (không đánh số trang): trường, đề tài, sinh viên Lưu Minh Quân, mã 2351260684, lớp 65TTNT, ngày.
   2. Mục lục có số trang; danh mục hình; danh mục bảng; danh mục từ viết tắt.
   3. Mở đầu.
   4. Chương 1 Phân tích: bài toán, người dùng, yêu cầu chức năng và phi chức năng, phân tích dữ liệu PASTIS24, use case.
   5. Chương 2 Thiết kế: kiến trúc tổng thể, thiết kế model, API contract, giao diện demo, container, pipeline CI/CD, thiết kế kiểm thử.
   6. Chương 3 Xây dựng: hiện thực từng module, thí nghiệm huấn luyện và kết quả, kiểm thử TC-01..10, tấn công ATK-01..10.
   7. Chương 4 Triển khai: Docker Hub, CI/CD chạy thật, hướng dẫn chạy, kiểm thử tải, vận hành, rủi ro còn lại.
   8. Kết luận và hướng phát triển; tài liệu tham khảo.
   9. Phụ lục A Liên kết: GitHub `https://github.com/quanluuu/DeepSatModels`; sản phẩm `https://hub.docker.com/r/quanluuu/deepsat-api`, `https://hub.docker.com/r/quanluuu/deepsat-demo`; design `https://www.figma.com/design/5rXUrmRSR7ZuYUPyP1C54i` (tạo ở U3: tokens, components, màn hình Ready/Analyzed, 4 sơ đồ); data PASTIS (Zenodo 5012942, Google Drive của tác giả TSViT), weights (GitHub Release `weights-v1`).
   10. Phụ lục B Mã nguồn: listing các module chính (`api/`, `app/`, `models/TSViT/`, `scripts/`, `tests/`), có số dòng.
   11. Phụ lục C Bằng chứng: bảng "số liệu → file nguồn", danh sách commit.
2. PDF ≥ 200 trang, A4.
3. Không có trang trắng. Trang trắng: không có ảnh và chỉ có số trang / header.
4. Mọi `<img>` và hình SVG nằm trong `<figure>` có `<figcaption>` dạng "Hình c.n: ...". Mọi bảng có caption "Bảng c.n: ...".
5. Ảnh không bị kéo giãn: không `<img>` nào đặt cả `width` lẫn `height`; CSS ép `height: auto`.
6. Code: font monospace 9pt, có số dòng, tô màu cú pháp, không dòng nào dài hơn 80 ký tự, nên không dòng nào bị trình duyệt tự ngắt (dòng dài được ngắt ở nguồn listing).
7. Chương đồng đều: bốn chương chính (1-4), mỗi chương có số trang trong khoảng ±40% trung bình của bốn chương; mỗi chương có cùng khung: giới thiệu chương, các mục, tiểu kết chương.
8. Thiết kế đồng nhất sản phẩm: bảng màu lớp cây trồng, màu khung ROI `#ffd400` và tên "Crop recognition" dùng giống demo app và file Figma.
9. Định dạng: A4, Times New Roman 13pt, dãn dòng 1.5, lề trên/dưới 2 cm, trái 3 cm, phải 2 cm; mỗi chương bắt đầu trang mới; số trang giữa chân trang.
10. PDF không chứa email, token hay đường dẫn tuyệt đối của máy local.

## Tech Stack

- Nguồn: `docs/report/urd/chapters/*.html` (mảnh HTML theo thứ tự tên file), `docs/report/urd/style.css`.
- `docs/report/urd/build.py`: ghép các mảnh, sinh mục lục / danh mục hình / bảng, sinh listing mã nguồn bằng Pygments, ghi `docs/report/urd/urd.html` (file sinh ra, không commit).
- Phân trang, số trang, mục lục có số trang: Paged.js 0.4.3 (`docs/report/urd/vendor/paged.polyfill.js`, MIT).
- Xuất PDF: Chrome headless.
- `docs/report/urd/check.py`: kiểm tiêu chí 2-7, 10 trên HTML và PDF (pypdf).

## Commands

```bash
.venv/Scripts/python docs/report/urd/build.py                 # ghép HTML
.venv/Scripts/python docs/report/urd/build.py --pdf           # ghép + xuất docs/report/URD_DeepSatModels.pdf
.venv/Scripts/python docs/report/urd/check.py --min-pages 200 # kiểm tra
.venv/Scripts/python -m pytest -q tests/test_urd_report.py
```

## Boundaries

- Không sửa `report.html`, `testing_attack.html` và hai PDF cũ; chỉ đọc để lấy nội dung.
- Không commit `urd.html` sinh ra. PDF chỉ commit sau khi bạn duyệt.
- Không độn trang: nội dung nào lặp lại thì tham chiếu, không chép hai lần.

## Testing Strategy

- `tests/test_urd_report.py`: kiểm `check.py` bắt được trang trắng, ảnh thiếu caption, ảnh có cả width và height, dòng code quá dài.
- Mỗi task: build + check, mở PDF xem phần vừa viết.
- Task cuối: check với `--min-pages 200`, đối chiếu số liệu với Phụ lục C.
