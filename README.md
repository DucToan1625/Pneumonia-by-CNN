# Pneumonia Classification Using CNN

## 1. Giới thiệu đề tài

Dự án xây dựng mô hình mạng nơ-ron tích chập (Convolutional Neural Network – CNN) nhằm phân loại ảnh X-quang phổi thành hai lớp:

- **NORMAL:** Phổi bình thường.
- **PNEUMONIA:** Phổi có dấu hiệu viêm phổi.

Mô hình được xây dựng bằng PyTorch, huấn luyện trên bộ dữ liệu Chest X-Ray Images (Pneumonia) và tích hợp vào ứng dụng web Flask để minh họa khả năng dự đoán.

Đây là dự án nghiên cứu và học tập, không thay thế cho chẩn đoán của bác sĩ.

## 2. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình |
| PyTorch | Xây dựng và huấn luyện CNN |
| Torchvision | Tiền xử lý ảnh |
| NumPy, Pandas | Xử lý dữ liệu |
| Scikit-learn | Đánh giá mô hình |
| Matplotlib | Trực quan hóa |
| Flask | Xây dựng ứng dụng web |
| HTML, CSS, JavaScript | Giao diện người dùng |
| CUDA | Tăng tốc huấn luyện và dự đoán bằng GPU |

## 3. Dữ liệu

Sử dụng bộ dữ liệu Chest X-Ray Images (Pneumonia) từ Kaggle.

Sau quá trình loại bỏ ảnh trùng lặp chính xác và chia dữ liệu theo nhóm filename-derived group, tập dữ liệu có 5.824 ảnh.

### Phân chia dữ liệu

| Tập dữ liệu | NORMAL | PNEUMONIA | Tổng |
|---|---:|---:|---:|
| Train | 1.105 | 2.966 | 4.071 |
| Validation | 241 | 654 | 895 |
| Test | 233 | 625 | 858 |
| **Tổng** | **1.579** | **4.245** | **5.824** |

Việc chia theo nhóm tên file giúp hạn chế hiện tượng các ảnh có cùng định danh nhóm xuất hiện ở nhiều tập dữ liệu. Đây là filename-derived group split, không khẳng định các định danh nhóm đều đã được xác minh là mã bệnh nhân thực tế.

### Tiền xử lý

- Chuyển ảnh về ảnh xám (Grayscale).
- Thay đổi kích thước ảnh thành 224 × 224 pixel.
- Chuyển ảnh thành Tensor.
- Chuẩn hóa giá trị pixel bằng Mean = 0.5 và Standard Deviation = 0.5.

## 4. Kiến trúc mô hình CNN

Mô hình CNN được xây dựng từ đầu bằng PyTorch.

Kiến trúc gồm:

1. Convolution Block 1: 1 → 32 kênh.
2. Convolution Block 2: 32 → 64 kênh.
3. Convolution Block 3: 64 → 128 kênh.
4. Convolution Block 4: 128 → 256 kênh.
5. Adaptive Average Pooling.
6. Fully Connected: 256 → 128.
7. Dropout với tỷ lệ 0.4.
8. Fully Connected: 128 → 2.

Các lớp tích chập sử dụng Batch Normalization và ReLU. Các lớp Max Pooling được sử dụng để giảm kích thước đặc trưng không gian.

**Tổng số tham số có thể huấn luyện: 421.954.**

## 5. Huấn luyện mô hình

Cấu hình huấn luyện:

| Tham số | Giá trị |
|---|---|
| Optimizer | Adam |
| Learning Rate ban đầu | 0.001 |
| Loss Function | Weighted Cross Entropy Loss |
| Batch Size | 32 |
| Số epoch tối đa | 20 |
| Early Stopping | Patience = 5 |
| Scheduler | ReduceLROnPlateau |
| Thiết bị | CUDA (GPU) |

Checkpoint tốt nhất được lựa chọn dựa trên Validation Loss.

## 6. Kết quả đánh giá

Mô hình được đánh giá trên tập Test gồm 858 ảnh.

Tại ngưỡng phân loại 0.5:

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 95.80% |
| Precision | 95.38% |
| Recall (Sensitivity) | 99.04% |
| Specificity | 87.12% |
| F1-score | 97.17% |
| ROC-AUC | 99.31% |

Ma trận nhầm lẫn:

| Thực tế / Dự đoán | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 203 | 30 |
| PNEUMONIA | 6 | 619 |

Các kết quả trên phản ánh hiệu suất trên tập dữ liệu kiểm thử đã sử dụng, không đảm bảo hiệu quả tương đương trên dữ liệu bệnh viện hoặc quần thể khác.

## 7. Cấu trúc dự án

```text
Pneumonia_CNN/
│
├── app/
│   ├── __init__.py
│   ├── routes.py
│   └── templates/
│       └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
├── src/
│   ├── config.py
│   ├── model.py
│   ├── dataset.py
│   ├── train_group.py
│   ├── evaluate_group.py
│   ├── predict.py
│   └── prepare_group_dataset.py
│
├── dataset/
│   └── chest_xray_group_split/
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/
│   └── group_split/
│       └── best_model.pth
│
├── results/
│   └── group_split/
│
├── run.py
