# 🍬 Nassau Candy Distributor – Factory Reallocation & Shipping Optimization Recommendation System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20%26%20Clustering-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Geospatial%20%26%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![Status](https://img.shields.io/badge/Status-Project%2002%20Complete-2E7D32)]()

---

## 📋 Table of Contents

1. [Project Overview & Business Problem](#-project-overview--business-problem)
2. [Project Objectives](#-project-objectives)
3. [Dataset Overview & Key Columns](#-dataset-overview--key-columns)
4. [Data Cleaning & Preprocessing](#-data-cleaning--preprocessing)
5. [Exploratory Data Analysis (EDA) & Data Anomaly Audit](#-exploratory-data-analysis-eda--data-anomaly-audit)
6. [Official Factory Mapping (15 Products → 5 Factories)](#-official-factory-mapping-15-products--5-factories)
7. [Haversine Distance Calculation (KM & Miles)](#-haversine-distance-calculation-km--miles)
8. [Machine Learning Models & Evaluation Metrics](#-machine-learning-models--evaluation-metrics)
9. [Streamlit Dashboard Features (7 Workspace Pages)](#-streamlit-dashboard-features-7-workspace-pages)
10. [Technologies & Libraries Used](#-technologies--libraries-used)
11. [Project Folder Structure](#-project-folder-structure)
12. [Installation & Execution Instructions (Windows)](#-installation--execution-instructions-windows)
13. [Deployment & Repository Links](#-deployment--repository-links)
14. [Key Findings, Limitations & Future Improvements](#-key-findings-limitations--future-improvements)

---

## 🎯 Project Overview & Business Problem

**Nassau Candy Distributor** operates across multiple product divisions (`Chocolate`, `Sugar`, and `Other`) and regional territories (`Atlantic`, `Gulf`, `Interior`, and `Pacific`), supported by **five official manufacturing facilities** and a catalog of **15 distinct candy products**.

In supply chain and distribution operations, leadership needs visibility into:
- How orders, units, sales, and gross profit are distributed across regions, divisions, and products.
- How products map to specific manufacturing plants and how geographically separated those plants are.
- What patterns exist in calculated `Shipping Lead Time` (`Ship Date - Order Date`) and how machine learning models perform when predicting lead time from non-leaky order attributes.
- Which high-order product–region–factory combinations warrant investigation under **hypothetical** what-if lead-time or factory reassignment scenarios.

> **Important Scope & Simulation Disclaimer:** All factory reassignment comparisons and percentage lead-time reductions presented in this project are **hypothetical / simulated scenarios** for analytical exploration. Factory distances measure **inter-factory straight-line (Haversine) separation**, not customer delivery distances, and **no actual shipping cost savings are claimed**.

---

## 🚀 Project Objectives

- **Audit & Preprocess Order Records:** Load, validate, clean, and engineer calendar and unit-level features from `Nassau Candy Distributor Project 2.csv` (`10,194` rows) while documenting date-offset behavior in calculated shipping lead times.
- **Map Products to Factories:** Assign all **15 products** in the catalog to their **5 official factories** with verified geographic coordinates (`latitude` and `longitude`).
- **Compute Inter-Factory Haversine Distances:** Build pairwise distance matrices between all five factories in both **kilometers (km)** and **miles (mi)** to support **hypothetical** reassignment screening.
- **Train & Benchmark Leakage-Free ML Models:** Evaluate **Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** using `MAE`, `RMSE`, and `R²` without leaking `Ship Date`.
- **Segment Products & Simulate Scenarios:** Apply **K-Means clustering** to product metrics and build **hypothetical** what-if and reassignment simulators.
- **Deliver an Interactive Streamlit App:** Provide a 7-page interactive dashboard with live filtering, geospatial visualization, actual-vs.-predicted diagnostics, risk/priority screening, and CSV exports.

---

## 📊 Dataset Overview & Key Columns

The source file `Nassau Candy Distributor Project 2.csv` contains **10,194 records** across **8,549 unique orders** and **38,654 total units** (`141,783.63` total sales, `48,340.83` total cost, and `93,442.80` total gross profit in raw dataset units).

| Column Name | Role in Analysis | Description |
| :--- | :--- | :--- |
| `Row ID` | Identifier | Unique row identifier in the source CSV |
| `Order ID` | Identifier / Aggregation | Order identifier used to count unique orders (`nunique`) |
| `Order Date` | Temporal Feature | Order placement date (`DD-MM-YYYY` format in raw CSV; spans `2024-01-02` to `2025-12-31`) |
| `Ship Date` | Target Derivation Only | Shipment date (`DD-MM-YYYY` format in raw CSV; spans `2026-06-30` to `2030-06-28`; excluded from ML features to avoid leakage) |
| `Ship Mode` | Categorical Feature | Shipping mode/service level |
| `Customer ID` | Identifier | Customer identifier |
| `Country/Region` | Categorical / Geographic | Customer country/region field |
| `City` | Geographic Attribute | Customer destination city |
| `State/Province` | Geographic Attribute | Customer destination state or province |
| `Postal Code` | Geographic Attribute | Customer destination postal/ZIP code |
| `Division` | Categorical Feature | Product division (`Chocolate`, `Sugar`, `Other`) |
| `Region` | Categorical / Filter | Sales/distribution region (`Atlantic`, `Gulf`, `Interior`, `Pacific`) |
| `Product Name` | Categorical / Mapping Key | One of 15 candy products mapped to an official factory |
| `Sales` | Numeric Metric / Feature | Recorded order sales value |
| `Cost` | Numeric Metric / Feature | Recorded order cost value |
| `Gross Profit` | Numeric Metric / Feature | Recorded gross profit (`Sales - Cost`) |
| `Units` | Numeric Metric / Feature | Quantity of units ordered |
| `Shipping Lead Time` | Engineered Target | `(Ship Date - Order Date).dt.days` (`904` to `1,642` days across all `10,194` rows) |

---

## 🧹 Data Cleaning & Preprocessing

The verified preprocessing steps in the Streamlit application (`app (3).py`) are:

1. **Column Normalization & Date Parsing:** Strips whitespace from column headers and parses `Order Date` and `Ship Date` using `pd.to_datetime(..., dayfirst=True, errors="coerce")`.
2. **Numeric Conversion:** Converts `Sales`, `Gross Profit`, `Units`, and `Cost` to numeric values where those columns are present; missing or invalid numeric values are filled with `0`.
3. **Lead-Time Calculation & Validation:** Computes `Shipping Lead Time = (Ship Date - Order Date).dt.days`, drops rows with missing lead time, and retains non-negative lead times.
4. **Product Mapping:** Strips whitespace from `Product Name`, maps each product to its assigned factory, and adds the factory latitude and longitude.
5. **ML Feature Engineering:** Creates `Order_Year`, `Order_Month`, and `Order_DayOfWeek`. `Ship Date` is excluded from model features; preprocessing uses numeric and categorical pipelines fitted within the training split.

The Jupyter notebook may contain additional exploratory or engineered fields; the steps above describe what is directly implemented in the supplied Streamlit script.

---

## 🔍 Exploratory Data Analysis (EDA) & Data Anomaly Audit

### Summary Statistics (`n = 10,194` rows)
- **Regions (`4`):** `Atlantic`, `Gulf`, `Interior`, `Pacific`
- **Divisions (`3`):** `Chocolate`, `Other`, `Sugar`
- **Unique Products (`15`):** `100%` mapped across the `5` official factories
- **Calculated `Shipping Lead Time`:**
  - **Minimum:** `904` days
  - **Mean:** `1,320.84` days
  - **Median:** `1,274.0` days
  - **Maximum:** `1,642` days

### ⚠️ Why `Shipping Lead Time` Is `904–1,642` Days (Data Anomaly Explanation)
- All `Order Date` values in the dataset occur between **2024-01-02** and **2025-12-31**, while all `Ship Date` values occur between **2026-06-30** and **2030-06-28**.
- Because `Ship Date` is offset by roughly **2.5 to 4.5 years** after `Order Date`, subtracting the two dates yields **904 to 1,642 days** (`0` negative values and `0` standard IQR outliers).
- **Operational Interpretation:** These multi-year spans reflect a **date-offset characteristic in the dataset** rather than real-world physical transit days. All lead-time averages, model predictions, and what-if simulations are interpreted strictly within this dataset context without fabricating external transit times.

---

## 🏭 Official Factory Mapping (15 Products → 5 Factories)

All **15 products** in the dataset map deterministically to **5 official factories**:

| Official Factory | Latitude | Longitude | Mapped Products (`15` Total) |
| :--- | :---: | :---: | :--- |
| **Lot's O' Nuts** | `32.881893` | `-111.768036` | `Wonka Bar - Nutty Crunch Surprise`, `Wonka Bar - Fudge Mallows`, `Wonka Bar -Scrumdiddlyumptious` (`3`) |
| **Wicked Choccy's** | `32.076176` | `-81.088371` | `Wonka Bar - Milk Chocolate`, `Wonka Bar - Triple Dazzle Caramel` (`2`) |
| **Sugar Shack** | `48.119140` | `-96.181150` | `Laffy Taffy`, `SweeTARTS`, `Nerds`, `Fun Dip`, `Fizzy Lifting Drinks` (`5`) |
| **Secret Factory** | `41.446333` | `-90.565487` | `Everlasting Gobstopper`, `Lickable Wallpaper`, `Wonka Gum` (`3`) |
| **The Other Factory** | `35.117500` | `-89.971107` | `Hair Toffee`, `Kazookles` (`2`) |

---

## 🌍 Haversine Distance Calculation (KM & Miles)

Pairwise great-circle distances between the five official factory coordinates are calculated using the **Haversine formula** with Earth's mean radius $R = 6,371.0\text{ km}$ and conversion factor $1\text{ km} = 0.621371\text{ miles}$:

$$\Delta\phi = \phi_2 - \phi_1, \quad \Delta\lambda = \lambda_2 - \lambda_1$$

$$a = \sin^2\!\left(\frac{\Delta\phi}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\!\left(\frac{\Delta\lambda}{2}\right), \quad d = 2R\arcsin(\sqrt{a})$$

### Pairwise Distance Matrix — Kilometers (`km`)

| Factory | Lot's O' Nuts | Wicked Choccy's | Sugar Shack | Secret Factory | The Other Factory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lot's O' Nuts** | `0.00` | `2,869.07` | `2,137.81` | `2,098.59` | `2,020.57` |
| **Wicked Choccy's** | `2,869.07` | `0.00` | `2,189.19` | `1,339.21` | `889.07` |
| **Sugar Shack** | `2,137.81` | `2,189.19` | `0.00` | `863.72` | `1,533.82` |
| **Secret Factory** | `2,098.59` | `1,339.21` | `863.72` | `0.00` | `705.64` |
| **The Other Factory** | `2,020.57` | `889.07` | `1,533.82` | `705.64` | `0.00` |

### Pairwise Distance Matrix — Miles (`mi`)

| Factory | Lot's O' Nuts | Wicked Choccy's | Sugar Shack | Secret Factory | The Other Factory |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lot's O' Nuts** | `0.00` | `1,782.76` | `1,328.37` | `1,304.00` | `1,255.53` |
| **Wicked Choccy's** | `1,782.76` | `0.00` | `1,360.30` | `832.15` | `552.44` |
| **Sugar Shack** | `1,328.37` | `1,360.30` | `0.00` | `536.69` | `953.07` |
| **Secret Factory** | `1,304.00` | `832.15` | `536.69` | `0.00` | `438.46` |
| **The Other Factory** | `1,255.53` | `552.44` | `953.07` | `438.46` | `0.00` |

> **Distance Scope Note:** These distances measure **inter-factory straight-line (Haversine) distances** between manufacturing sites. Because customer coordinates are not present in the dataset, these figures do **not** represent factory-to-customer shipping distances or actual freight mileage.

---

## 🤖 Machine Learning Models & Evaluation Metrics

Three regression models were trained on an `80/20` train-test split (`random_state=42`) to predict `Shipping Lead Time` from `Ship Mode`, `Country/Region`, `Region`, `Division`, `Factory`, `Units`, `Sales`, `Cost`, `Gross Profit`, `Order_Year`, `Order_Month`, and `Order_DayOfWeek` (`Ship Date` excluded).

### Notebook Evaluation Results (`Nassau_Candy_Project_2.ipynb`, `RandomForestRegressor(n_estimators=150)`)

| Model | MAE (Days) | RMSE (Days) | R² |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | `159.51` | `169.39` | `0.5943` |
| **Random Forest Regressor** | `146.64` | `176.04` | `0.5618` |
| **Linear Regression** | `181.34` | `182.41` | `0.5295` |

*(Note: The notebook result table above is documented separately from the live dashboard. In `app (3).py`, models retrain on the currently filtered data; the Random Forest uses `n_estimators=100` in the app, and filtered-slice metrics can differ from notebook results.)*

---

## 🖥️ Streamlit Dashboard Features (7 Workspace Pages)

The interactive Streamlit dashboard (`app (3).py`) preserves a cohesive cream (`#F5F2EC`), charcoal (`#202725`), and terracotta (`#D96F3D`) visual theme with a collapsible global filter bar (**Region** and **Product Name**) and **7 workspace pages**:

1. **Overview:** Executive KPI cards (unique orders, sales, gross profit, average shipping lead time), regional sales bar chart, profit share donut chart, monthly sales trend area chart, and a **live ML model comparison** table (`MAE`, `RMSE`, `R²`) paired with an interactive **Actual vs. Predicted** scatter plot and $y = x$ reference line.
2. **Revenue & Profit:** Commercial KPIs (sales, gross profit, profit margin %), top 10 products by sales, sales vs. gross profit bubble scatter (sized by units), product performance table, and CSV export (`product_performance.csv`).
3. **Region Analysis:** Regional sales, average shipping lead time, top sales region, region × product lead-time breakdown table, CSV export (`region_product_analysis.csv`), and lead-time data quality note.
4. **Factory Optimization:** Interactive Plotly geospatial map (`px.scatter_geo`) of all **5 official factories**, **product-to-factory assignment table** with risk indicators and recommendations + CSV export (`product_factory_mapping.csv`), **pairwise Haversine distance matrix** (`km` and `mi` toggle + heatmap), and a **hypothetical factory reassignment simulator** + CSV export (`simulated_factory_reassignment.csv`), explicitly labeled as simulated with no claimed shipping cost savings.
5. **Product Clusters:** **K-Means clustering** (`n_clusters=3` on standardized sales, profit, units, and average shipping lead time) with cluster scatter plot, cluster summary table, and product-level cluster assignments.
6. **What-if Simulator:** Interactive slider (`5%` to `30%`, step `5%`) modeling a **hypothetical** percentage reduction in calculated shipping lead time, current vs. hypothetical average comparison chart, region × product scenario table, CSV export (`what_if_scenario.csv`), and explicit hypothetical disclaimer.
7. **Recommendations:** Screening table of region × factory × product combinations ranked by a **hypothetical** `20%` lead-time reduction priority score (`hypothetical days saved per order × unique orders`), `Risk_Level` and `Priority` indicators, top 15 chart, actionable validation steps, and CSV export (`recommendation_register.csv`).

---

## 🛠️ Technologies & Libraries Used

- **Programming Language:** Python `3.10+`
- **Data Manipulation & Numerics:** `pandas`, `numpy`
- **Machine Learning & Clustering:** `scikit-learn` (`train_test_split`, `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor`, `KMeans`, `mean_absolute_error`, `mean_squared_error`, `r2_score`)
- **Interactive & Static Visualization:** `plotly` (`plotly.express`, `plotly.graph_objects`), `matplotlib`, `seaborn`
- **Web Application Framework:** `streamlit`
- **Notebook Environment:** Jupyter Notebook (`Nassau_Candy_Project_2.ipynb`)

---

## 📁 Project Folder Structure

```text
nassau-candy-project-2/
├── Nassau Candy Distributor Project 2.csv   # Source dataset (10,194 rows, 18 raw columns)
├── Nassau_Candy_Project_2.ipynb              # End-to-end analysis, geospatial, ML & clustering notebook
├── app (3).py                                    # Interactive 7-page Streamlit dashboard
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation

````

## 💻 Installation & Execution Instructions (Windows)

Follow these steps in **Command Prompt (`cmd`)** or **PowerShell** on Windows:

### 1. Open Terminal in Your Project Folder

DOS

```
cd C:\path\to\your\nassau-candy-project-2

```

### 2. Create and Activate a Virtual Environment

DOS

```
python -m venv .venv
.venv\Scripts\activate

```

### 3. Install Required Libraries

If you have a `requirements.txt` file:

DOS

```
pip install --upgrade pip
pip install -r requirements.txt

```

Or install all required packages directly:

DOS

```
pip install streamlit pandas numpy plotly scikit-learn matplotlib seaborn jupyter

```

### 4. Run the Jupyter Notebook

DOS

```
jupyter notebook Nassau_Candy_Project_2.ipynb

```

*(In Jupyter, select **Kernel → Restart & Run All** to reproduce all notebook outputs.)*

### 5. Run the Streamlit Dashboard

DOS

```
py -m streamlit run "app (3).py"
```

Your default browser will open at `http://localhost:8501`. Make sure `Nassau Candy Distributor Project 2.csv` remains in the same folder as `app (3).py` (or upload it directly in the app if no CSV is detected).

**Important implementation notes:** The app currently formats monetary values with a `₹` symbol; confirm the source dataset's currency/unit before interpreting that symbol as verified currency. When loading automatically, the script reads the first `.csv` file found in its folder, so keep the intended Nassau Candy dataset as the only CSV there, or use the in-app uploader.

## 🔗 Deployment & Repository Links

- **GitHub Repository:** `https://github.com/<your-username>/<your-repo-name>` *(replace with your GitHub URL)*
- **Streamlit Community Cloud App:** `https://<your-app-name>.streamlit.app` *(replace with your deployed Streamlit URL)*

## 📌 Key Findings, Limitations & Future Improvements

### Key Findings

- **Complete Catalog Coverage:** All **15 products** across **10,194 records** map cleanly to **5 official factories** (`Lot's O' Nuts`, `Wicked Choccy's`, `Sugar Shack`, `Secret Factory`, and `The Other Factory`) with `0` unmapped products.
- **Wide Inter-Factory Geographic Spread:** Pairwise Haversine distances between factories range from **705.64 km** (`438.46 mi`) between `Secret Factory` and `The Other Factory` up to **2,869.07 km** (`1,782.76 mi`) between `Lot's O' Nuts` and `Wicked Choccy's`.
- **Model Performance on Dataset Lead Time:** Among the three tested models on the full dataset, **Gradient Boosting Regressor** achieved the lowest RMSE (`169.39` days, `R² = 0.5943`), while **Random Forest Regressor** achieved the lowest MAE (`146.64` days, `RMSE = 176.04`, `R² = 0.5618`) compared to **Linear Regression** (`MAE = 181.34`, `RMSE = 182.41`, `R² = 0.5295`).

### Limitations

- **Multi-Year Lead-Time Offset (`904–1,642` Days):** Because `Order Date` values fall in `2024–2025` and `Ship Date` values fall in `2026–2030`, calculated lead times are unusually long and do not represent real-world physical transit durations.
- **No Customer Coordinates or Freight Rates:** The dataset lacks customer latitude/longitude, warehouse capacity limits, and per-mile/per-km carrier costs. Therefore, factory distances are strictly **inter-factory distances**, reassignment and what-if analyses are **hypothetical**, and **no shipping cost savings are claimed**.
- **Moderate Predictive Explanatory Power:** Without real-world carrier routing, dispatch queues, or external logistics covariates, ML models explain roughly `53%–59%` of variance (`R²`) on the full dataset.

### Future Improvements

1. **Audit Source Date Fields:** Verify `Order Date` and `Ship Date` formatting and business rules with the data source owner to confirm whether the 2026–2030 ship dates are intentional synthetic/future test dates.
2. **Enrich Geospatial & Logistics Data:** Incorporate geocoded customer destinations, actual multi-leg routing distances, factory production capacities, and verified carrier cost tables before evaluating real-world reallocation or cost impacts.
3. **Add Time-Aware Validation & Feature Engineering:** Once verified operational dates and transit features are available, test time-series/group cross-validation and domain-specific fulfillment features.
