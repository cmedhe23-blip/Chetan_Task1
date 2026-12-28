# 🏡 House Price Prediction using Linear Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-success.svg)]()

> **Oasis Infobyte Data Science Internship - Level 2 | Task 1**

An end-to-end machine learning project that predicts residential house sale prices using linear regression techniques on the Ames Housing Dataset.

---

## 📊 Project Overview

This project builds, evaluates, and interprets a comprehensive linear regression pipeline to predict house sale prices (`SalePrice`) from structural, spatial, room-count, age, and build-quality features.

### Key Highlights
- **Dataset:** Ames Housing Dataset (1,460 properties, 81 features)
- **Models:** OLS Linear Regression, Ridge Regression, Lasso Regression
- **Best Performance:** R² = 0.8648, RMSE = $32,204.70
- **Focus:** Model interpretability and statistical validation

---

## 🎯 Objectives

1. ✅ Conduct comprehensive exploratory data analysis (EDA)
2. ✅ Perform domain-driven feature selection and engineering
3. ✅ Build leakage-free preprocessing pipeline
4. ✅ Train and compare multiple regression models
5. ✅ Validate models with diagnostic plots and residual analysis
6. ✅ Interpret coefficients to identify key price drivers

---

## 📁 Repository Structure

```
Task_1_House_Prices_Linear_Regression/
├── house_price_prediction.ipynb    # Main Jupyter notebook with full analysis
├── PRD_Task_1_House_Price_Prediction.md  # Product Requirements Document
├── README.md                        # This file
└── requirements.txt                 # Python dependencies (see root)
```

---

## 🔧 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Start

```bash
# Clone the repository
git clone https://github.com/cmedhe23-blip/Chetan_Task1.git
cd Chetan_Task1

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook house_price_prediction.ipynb
```

### Required Libraries

```python
pandas==2.0.0+
numpy==1.24.0+
matplotlib==3.7.0+
seaborn==0.12.0+
scikit-learn==1.3.0+
jupyter
```

---

## 📊 Dataset Information

**Source:** Ames Housing Dataset (Iowa, USA)

| Attribute | Details |
|-----------|---------|
| **Rows** | 1,460 residential properties |
| **Columns** | 81 (79 features + Id + SalePrice) |
| **Target Variable** | `SalePrice` (continuous, in USD) |
| **Features Used** | 23 carefully selected features |
| **Missing Values** | Handled via median/mode imputation |

### Selected Features (23 total)

**Numerical Features (15):**
- Living Area: `GrLivArea`, `TotalBsmtSF`, `LotArea`, `LotFrontage`, `GarageArea`
- Capacity: `GarageCars`, `TotRmsAbvGrd`, `BedroomAbvGr`, `FullBath`, `HalfBath`
- Quality: `OverallQual`, `OverallCond`
- Age: `HouseAge`, `RemodAge`, `YrSold`

**Categorical Features (8):**
- `Neighborhood`, `MSZoning`, `BldgType`, `HouseStyle`
- `CentralAir`, `KitchenQual`, `ExterQual`, `Foundation`

---

## 🧪 Methodology

### 1. Exploratory Data Analysis
- Target distribution analysis (SalePrice skewness: 1.88)
- Missing value assessment (19 columns with nulls)
- Correlation analysis with heatmaps
- Outlier detection

### 2. Feature Engineering
```python
# Created deterministic age features
HouseAge = YrSold - YearBuilt
RemodAge = YrSold - YearRemodAdd
```

### 3. Preprocessing Pipeline
- **Train-Test Split:** 80/20 stratified by price range
- **Missing Value Imputation:** 
  - Numerical: Median imputation
  - Categorical: Mode imputation
- **Scaling:** StandardScaler for numerical features
- **Encoding:** One-Hot Encoding for categorical features

### 4. Models Trained

| Model | Description | Regularization |
|-------|-------------|----------------|
| **OLS Linear Regression** | Baseline model | None |
| **Ridge Regression** | L2 regularization | α tuned via cross-validation |
| **Lasso Regression** | L1 regularization + feature selection | α tuned via cross-validation |

### 5. Evaluation Metrics
- **R² Score:** Variance explained by the model
- **RMSE:** Root Mean Squared Error (in dollars)
- **MAE:** Mean Absolute Error
- **Residual Diagnostics:** Homoscedasticity, normality checks

---

## 📈 Results

### Model Performance Comparison

| Model | Test R² | Test RMSE | Features Used |
|-------|---------|-----------|---------------|
| **OLS Linear Regression** | **0.8648** | **$32,204.70** | 66 (after encoding) |
| **Ridge Regression** | 0.8639 | $32,299.40 | 66 |
| **Lasso Regression** | 0.8605 | $32,594.09 | 51 (auto-selected) |

### Key Findings

#### Top Positive Price Drivers (Coefficient Analysis)
1. **GrLivArea** (Above-ground living area) - Strongest predictor
2. **OverallQual** (Overall material/finish quality)
3. **Neighborhood_NridgHt** (Northridge Heights - premium area)
4. **TotalBsmtSF** (Total basement square footage)
5. **GarageArea** (Garage size)

#### Top Negative Price Drivers
1. **HouseAge** (Property depreciation)
2. **MSZoning_C (all)** (Commercial zoning)
3. **KitchenQual_Fa** (Fair kitchen quality vs. Excellent)

#### Statistical Validation
✅ **Residuals approximately normally distributed**  
✅ **No strong heteroscedasticity patterns**  
✅ **Linear assumptions satisfied**  
✅ **Low multicollinearity after feature selection**

---

## 📊 Visualizations

The notebook includes 10+ comprehensive visualizations:

1. **Target Distribution**
   - SalePrice histogram with KDE
   - Boxplot for outlier inspection

2. **Correlation Analysis**
   - Heatmap of numerical features vs. SalePrice
   - Feature correlation matrix

3. **Model Diagnostics**
   - Actual vs. Predicted scatter plots (all 3 models)
   - Residual plots (residuals vs. fitted values)
   - Q-Q plots for normality checks

4. **Feature Importance**
   - Coefficient bar charts (top 10 positive/negative)
   - Lasso feature selection results

---

## 🔑 Key Insights

### Business Implications

1. **Living Space Matters Most:** Every additional sq. ft. of living area significantly increases price
2. **Quality Over Quantity:** Overall build quality (`OverallQual`) is more important than raw room counts
3. **Location, Location, Location:** Neighborhood (e.g., Northridge Heights) can add $20k-$40k to valuations
4. **Age Depreciation:** Houses lose value as they age, but remodeling mitigates this effect
5. **Garage Value:** Garage size and capacity are strong predictors of price

### Model Selection Rationale

**Why OLS won:**
- Highest R² and lowest RMSE
- Interpretable coefficients for stakeholders
- Satisfies regression assumptions
- Regularization didn't improve performance (low multicollinearity)

**When to use Ridge/Lasso:**
- Ridge: When all features should be retained but shrunk
- Lasso: When automatic feature selection is desired (reduced 66→51 features)

---

## 🛠️ Technical Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.8+** | Programming language |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computations |
| **Scikit-learn** | Machine learning models and preprocessing |
| **Matplotlib** | Static visualizations |
| **Seaborn** | Statistical data visualization |
| **Jupyter Notebook** | Interactive development environment |

---

## 🚀 Usage

### Running the Full Pipeline

```python
# 1. Load data
df = pd.read_csv("../data/ames_house_prices.csv")

# 2. Feature engineering
df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
                          ('scaler', StandardScaler())]), numeric_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                          ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
    ])

# 5. Train model
model = Pipeline([('preprocessor', preprocessor),
                  ('regressor', LinearRegression())])
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"R²: {r2:.4f}, RMSE: ${rmse:,.2f}")
```

### Making Predictions

```python
# Example: Predict price for a new house
new_house = {
    'GrLivArea': 2000,
    'OverallQual': 8,
    'TotalBsmtSF': 1500,
    'Neighborhood': 'NridgHt',
    'YrSold': 2010,
    # ... other features
}

predicted_price = model.predict(pd.DataFrame([new_house]))
print(f"Predicted Sale Price: ${predicted_price[0]:,.2f}")
```

---

## 📚 Documentation

- **[Product Requirements Document (PRD)](PRD_Task_1_House_Price_Prediction.md)** - Detailed project specifications
- **[Jupyter Notebook](house_price_prediction.ipynb)** - Full analysis with code and visualizations

---

## 🎓 Learning Outcomes

This project demonstrates proficiency in:

✅ **Data Science Workflow:** End-to-end ML pipeline from EDA to deployment  
✅ **Feature Engineering:** Domain-driven feature creation and selection  
✅ **Statistical Modeling:** Linear regression theory and application  
✅ **Model Evaluation:** Comprehensive diagnostics and validation  
✅ **Regularization Techniques:** Ridge and Lasso comparison  
✅ **Data Visualization:** Effective communication of insights  
✅ **Code Quality:** Clean, documented, reproducible code  

---

## 🤝 Contributing

This is a completed internship project, but suggestions and feedback are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -m 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Chetan Medhane**

- GitHub: [@cmedhe23-blip](https://github.com/cmedhe23-blip)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/your-profile) <!-- Add your LinkedIn -->
- Email: <!-- Add your email if you want -->

---

## 🙏 Acknowledgments

- **Oasis Infobyte** for the internship opportunity
- **Dean De Cock** for compiling the Ames Housing Dataset
- **Scikit-learn** community for excellent documentation
- **Stack Overflow** community for problem-solving support

---

## 📊 Project Statistics

![GitHub repo size](https://img.shields.io/github/repo-size/cmedhe23-blip/Chetan_Task1)
![GitHub last commit](https://img.shields.io/github/last-commit/cmedhe23-blip/Chetan_Task1)
![GitHub stars](https://img.shields.io/github/stars/cmedhe23-blip/Chetan_Task1?style=social)

---

## 🔗 Related Projects

- [Task 2: Wine Quality Prediction](https://github.com/cmedhe23-blip/Chetan_Task2) <!-- Update when created -->
- [Task 3: Fraud Detection](https://github.com/cmedhe23-blip/Chetan_Task3) <!-- Update when created -->
- [Task 4: Google Play Store Analysis](https://github.com/cmedhe23-blip/Chetan_Task4) <!-- Update when created -->
- [Task 5: Autocomplete & Autocorrect](https://github.com/cmedhe23-blip/Chetan_Task5) <!-- Update when created -->

---

**⭐ If you found this project helpful, please consider giving it a star!**

---

*Last Updated: December 28, 2026*
