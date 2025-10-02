# Cải thiện nhận dạng tên thực thể cho các thực thể mới xuất hiện bằng cách tích hợp đặc trưng động từ cơ sở tri thức

## Thành viên nhóm 1

| MSSV    | Họ và Tên        |
| ------- | ---------------- |
| 2591320 | Nguyễn Thành Quí |
| 2591306 | Châu Hoàng Kha   |
| 2591314 | Trần Thị Bảo My  |


## Tóm tắt

Nhận dạng tên thực thể (Named Entity Recognition– NER) là một nhiệm vụ nền tảng trong xử lý ngôn ngữ tự nhiên (NLP), nhưng các hệ thống truyền thống, đặc biệt là những hệ thống dựa trên trường ngẫu nhiên có điều kiện (Conditional Random Fields– CRFs), thường gặp khó khăn trong việc nhận dạng các thực thể mới xuất hiện do sự phụ thuộc vào các đặc trưng được thiết kế thủ công và các bộ từ điển tĩnh. Các thực thể như tên công ty mới, sản phẩm công nghệ, hoặc các thuật ngữ tiếng lóng xuất hiện hàng ngày không có trong dữ liệu huấn luyện, dẫn đến hiệu suất của mô hình bị suy giảm đáng kể. Bài báo này đề xuất một phương pháp mới để cải thiện hiệu suất của CRF trên các thực thể mới xuất hiện bằng cách tích hợp một tập hợp các đặc trưng động được khai thác gần thời gian thực từ các cơ sở tri thức công cộng như Wikipedia và Wikidata. Chúng tôi giới thiệu các đặc trưng như "tiêu đề bài viết mới trên Wikipedia", "tần suất chỉnh sửa gần đây" và "liên kết ngữ nghĩa từ Wikidata". Thực nghiệm trên một tập dữ liệu được bổ sung các thực thể mới cho thấy mô hình CRF được tăng cường của chúng tôi đã cải thiện đáng kể điểm F1 so với một hệ thống CRF cơ sở, đặc biệt là khả năng "recall" (độ phủ) đối với các thực thể chưa từng thấy. 

## Hình ảnh chạy kết quả

![Hình ảnh 1](Log1.png)
![Hình ảnh 2](Log2.png)
![Hình ảnh 3](Log3.png)
![Hình ảnh 4](Log4.png)
![Hình ảnh 5](Log5.png)
![Hình ảnh 6](Log6.png)
![Hình ảnh 7](Log7.png)

