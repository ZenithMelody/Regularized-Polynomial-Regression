# 🏥 Medical Cost Prediction via Regularized Linear Regression

## 🌐 Dataset used:
-  https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv

## ✨ What does it do? / Project  Evolution
* This is an updated iteration of my [Original Insurance Predictor project](https://github.com/ZenithMelody/insurance_clean.py)
* *Original model used a basic linear regression, this version introduces **Polynominal Features** and **Ridge Regularization** to handle non-linear trends and prevent overfitting.
* **Improvement:** Accuracy (R2) increased to ~0.85

## 🛠️ Tech Stack
* **Language:** Python 3.11.9
* **Library:** 
  * `scikit-learn`
  * `pandas` and `numpy` (data manipulation)
  * `matplotlib` and `seaborn` (data visualization)
* **Algorithim:** Regularized Linear Regression
* 
## 🚀 How to tune
degree=1 means no effect | Lets the "straight line" bend into a curve. 
```bash
poly = PolynomialFeatures(degree=3, include_bias=False)
```
Alpha=0: Regular Linear Regression | Higher Alpha: More compression. Prevents the model from overreacting to noise.
```bash
model = Ridge(alpha=1) 
```
## 🚀 How to Run
### Prerequisites
Ensure you have Python installed. You can install the required libraries using pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```
  
## 📊 Visuals
| Before | After |
| :---: | :---: |
| <img width="292" height="241" alt="{BB1904EB-8438-44F0-8757-F27438789D6B}" src="https://github.com/user-attachments/assets/4de1d963-3acf-487e-a6eb-1962c2b5bef3" /> | <img width="387" height="312" alt="{EF8FACD3-CCB3-4EFC-B9F6-66C5839AA9A7}" src="https://github.com/user-attachments/assets/203bfdb0-0fd4-4205-99ef-bba2d783e4e1" /> |
| <img width="1127" height="1154" alt="{2D9C0248-D485-4000-9367-8E2355367755}" src="https://github.com/user-attachments/assets/a62f1a3d-8f6a-4c44-9263-0ac71665008c" /> | <img width="1194" height="1241" alt="{2B688F62-4D29-4D73-8CBB-09021EF7AAC3}" src="https://github.com/user-attachments/assets/b953d35a-c822-41fb-8c35-fd223f7d64cd" /> |
| <img width="1127" height="1176" alt="{D8049FE1-8EC4-4C80-8EB8-259F5C9DB126}" src="https://github.com/user-attachments/assets/80d344ba-4248-42ed-a71e-1b9a5a41fbe8" /> | <img width="1123" height="1150" alt="{F5D459F3-1FCE-4E79-AE33-DE600D5ABC52}" src="https://github.com/user-attachments/assets/2a9454d5-d60f-40ea-abfa-41a824543de3" /> |




