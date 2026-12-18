# upscaler-bench

Benchmark các model upscale trong app **Image Toolbox** (`T8RIN/imagetoolbox-models`: thư mục `upscalers/` và `onnx/enhance/upscale/`),
rồi gói kết quả để đưa Claude xem model nào xứng đáng giữ lại.

## Cách dùng (3 bước)

1. Tạo repo GitHub, push toàn bộ thư mục này lên (Settings → Actions → General → Workflow permissions: **Read and write**).
2. Actions → **01 - Setup data** → Run. Tải 30 ảnh photo (DIV2K valid) + 30 ảnh anime (stream từ Hugging Face), crop 384×384 vùng nhiều chi tiết,
   rồi commit vào `data/` để mọi lần test dùng đúng cùng ảnh.
   - Muốn dùng ảnh riêng: bỏ ảnh vào `data/photo_source/` hoặc `data/anime_source/` rồi chạy lại.
   - Dataset anime mặc định `pepper13/anime-captions`; đổi bằng input `anime_dataset` nếu dataset này lỗi/đổi.
3. Actions → **02 - Benchmark upscale models** → Run. Mỗi (suite × model) chạy 1 job song song. Cuối cùng job `report` tạo artifact **claude_package**.
   Tải `claude_package.zip`, giải nén, gửi cho Claude: `summary.md` + các ảnh trong `grids/` (muốn xem ảnh full từng model: `outputs/<suite>/<model>/<mode>/`, mốc HR/LR/Bicubic ở `_reference/`) (prompt có sẵn trong `PROMPT_FOR_CLAUDE.md`).

## Cách test

| | |
|---|---|
| Photo | 22 model chung (1x/2x/3x/4x), 30 ảnh DIV2K |
| Anime | `RealESR-AnimeVideo-x4v3`, `RealESRGAN_x4plus_anime_4B32F`, `RealESRGAN_x4plus_anime_6B` + 5 model tổng quát làm mốc, 30 ảnh anime |
| Degrade | `clean` = bicubic thuần; `real` = blur + resize ngẫu nhiên + noise + JPEG q55-85. Model 1x: `deblur` / `unresize` |
| Metric | PSNR-Y, SSIM-Y, GMSD, tỉ lệ độ sắc so với HR, thời gian/ảnh, kích thước model; luôn kèm mốc **bicubic** |
| Điểm | xếp hạng phần trăm trong cùng nhóm (suite × scale × mode) |

Model x2 / x3 / x4 không so sánh trực tiếp với nhau (bài toán khác độ khó) — chỉ xếp hạng trong cùng scale.

## Lưu ý

- Số liệu chỉ là phần một: PSNR/SSIM thưởng cho ảnh mượt, model GAN thường bị chấm thấp dù nhìn đẹp. Vì vậy gói gửi Claude có lưới ảnh crop chi tiết để xem bằng mắt.
- File `.ort` (định dạng ORT của Android) chạy bằng onnxruntime CPU trên desktop; model nào không load được sẽ nằm ở mục "Model lỗi" trong `summary.md`, không làm hỏng cả workflow.
- Model fp16 (`UltraSharpV2_Lite_fp16`) có thể chậm/lỗi trên CPU; kết quả vẫn được ghi lại.
- Model có input shape cố định được chia tile (overlap 8px); shape động thì pad về bội số rồi chạy cả ảnh.
- Thêm/bớt model: sửa `bench/models.json` (`scale`, `suites`, `pad_mult`). Chạy lại một vài model: input `only` ở workflow 02.
- Phiên bản thư viện đã ghim trong `requirements*.txt`.
- Thời gian trên runner CPU chỉ để so sánh tương đối giữa các model, không phản ánh tốc độ trên điện thoại.
