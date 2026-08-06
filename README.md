# 🛒 Market Basket Analysis using Association Rule Mining

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter&logoColor=white)
![Mlxtend](https://img.shields.io/badge/Library-Mlxtend-green?style=for-the-badge)
![Domain](https://img.shields.io/badge/Domain-Retail%20%26%20E--Commerce-purple?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

---

## 📌 Table of Contents
1. [Executive Summary](#-executive-summary)
2. [Project Architecture & Repository Structure](#-project-architecture--repository-structure)
3. [Dataset Overview](#-dataset-overview)
4. [Methodology & Workflow](#-methodology--workflow)
5. [Theoretical Background & Key Metrics](#-theoretical-background--key-metrics)
6. [Results & Business Insights](#-results--business-insights)
7. [Prerequisites & Installation](#-prerequisites--installation)
8. [How to Run the Notebook](#-how-to-run-the-notebook)
9. [Actionable Recommendations](#-actionable-recommendations)
10. [Future Scope](#-future-scope)

---

## 📖 Executive Summary

**Market Basket Analysis (MBA)** is a foundational data mining and unsupervised machine learning technique utilized by retailers and e-commerce platforms to discover hidden buying patterns and product associations in transaction databases.

This repository features an end-to-end implementation in [`Market_Basket_Association_Rules.ipynb`](Market_Basket_Association_Rules.ipynb) that applies the **Apriori Algorithm** to analyze thousands of point-of-sale customer transactions (`Market_Basket_Optimisation.csv`). By uncovering frequent item combinations and calculating metrics like **Support**, **Confidence**, **Lift**, **Conviction**, and **Zhang's Metric**, this project provides strategic recommendations for product bundling, shelf placement, cross-selling, and targeted promotional campaigns.

---

## 📁 Project Architecture & Repository Structure

```text
├── Market_Basket_Association_Rules.ipynb  # Primary notebook with full Apriori pipeline
├── Cohort85_Association_24012026.ipynb    # Extended notebook (includes Isolation Forest EDA)
├── Market_Basket_Optimisation.csv         # Transactional dataset (7,500 rows x 20 columns)
└── README.md                              # Comprehensive project documentation
```

---

## 📊 Dataset Overview

The project utilizes the `Market_Basket_Optimisation.csv` dataset, which captures retail transactions recorded over a specified period.

| Attribute | Description |
| :--- | :--- |
| **Total Transactions (Rows)** | `7,500` customer carts |
| **Max Items per Cart (Cols)** | `20` items (variable length transactions) |
| **Format** | Unstructured sparse CSV (variable item counts per row filled with NaNs) |
| **Key Categories** | Produce, Dairy, Meat, Frozen Foods, Beverages, Snacks, Personal Care |

### Data Representation Sample

```csv
shrimp,almonds,avocado,vegetables mix,green grapes,whole weat flour,yams,...
burgers,meatballs,eggs
chutney
turkey,avocado
mineral water,milk,energy bar,whole wheat rice,green tea
```

---

## ⚙️ Methodology & Workflow

The pipeline implemented in [`Market_Basket_Association_Rules.ipynb`](Market_Basket_Association_Rules.ipynb) follows standard data science lifecycle practices:

```mermaid
flowchart LR
    A[Raw CSV Data] --> B[Data Preprocessing]
    B --> C[One-Hot Matrix Transformation]
    C --> D[Apriori Frequent Itemsets]
    D --> E[Association Rules Extraction]
    E --> F[Metric Evaluation & Insights]
```

### 1. Data Ingestion & Preprocessing
* Loaded raw CSV using `pandas.read_csv()`.
* Iterated through transaction rows, stripping `NaN` missing values to compile clean Python lists of items per transaction cart:
  ```python
  transactions = df.apply(lambda row: row.dropna().tolist(), axis=1).tolist()
  ```

### 2. Transaction Matrix Construction
* Utilized `TransactionEncoder` from `mlxtend.preprocessing` to transform variable-length transaction lists into a boolean matrix ($7500 \times N_{\text{unique\_items}}$):
  ```python
  from mlxtend.preprocessing import TransactionEncoder
  te = TransactionEncoder()
  x = te.fit_transform(transactions)
  df_x = pd.DataFrame(x, columns=te.columns_)
  ```

### 3. Frequent Itemset Generation
* Applied the **Apriori Algorithm** (`mlxtend.frequent_patterns.apriori`) with a minimum support threshold `min_support = 0.01` (1% of transactions, equivalent to appearing in at least 75 carts):
  ```python
  frequent_itemsets = apriori(df_x, min_support=0.01, use_colnames=True)
  ```
* Yielded **259 frequent itemsets** (including 1-item, 2-item, and 3-item combinations).

### 4. Mining Association Rules
* Extracted association rules (`mlxtend.frequent_patterns.association_rules`) filtering by Lift (`metric='lift'`, `min_threshold=1.0`):
  ```python
  rules = association_rules(frequent_itemsets, metric='lift', min_threshold=1.0)
  ```
* Generated **408 valid association rules**.

---

## 🧮 Theoretical Background & Key Metrics

Association rules are expressed in the form $A \Rightarrow B$, where $A$ is the **Antecedent** (item/items bought first) and $B$ is the **Consequent** (item/items bought in consequence).

### 1. Support
Measures how frequently an itemset appears in the dataset.
$$\text{Support}(A \Rightarrow B) = P(A \cap B) = \frac{\text{Count}(A \cap B)}{N}$$

### 2. Confidence
Measures the conditional probability that a customer buys item $B$ given that they bought item $A$.
$$\text{Confidence}(A \Rightarrow B) = P(B|A) = \frac{\text{Support}(A \cap B)}{\text{Support}(A)}$$

### 3. Lift
Measures how much more often $A$ and $B$ occur together than would be expected if they were statistically independent.
$$\text{Lift}(A \Rightarrow B) = \frac{\text{Support}(A \cap B)}{\text{Support}(A) \times \text{Support}(B)}$$
* **$\text{Lift} = 1$**: $A$ and $B$ are independent.
* **$\text{Lift} > 1$**: Positive correlation (items boost sales of each other).
* **$\text{Lift} < 1$**: Negative correlation (items substitute each other).

### 4. Advanced Evaluation Metrics Provided
* **Leverage**: Difference between observed co-occurrence and expected independence support.
* **Conviction**: Ratio of expected frequency that $A$ occurs without $B$ if independent over observed frequency of incorrect predictions.
* **Zhang's Metric**: Measures bounded association degree ranging between $-1$ and $+1$.
* **Kulczynski & Jaccard Measures**: Measure similarity and directional interest between antecedents and consequents.

---

## 📈 Results & Business Insights

### Top Frequently Purchased Single Items
1. **Mineral Water**: ~23.83% support (Top anchor product in the store)
2. **Eggs**: ~17.97% support
3. **Spaghetti**: ~17.41% support
4. **French Fries**: ~17.09% support
5. **Chocolate**: ~16.39% support
6. **Green Tea**: ~13.21% support
7. **Milk**: ~12.96% support

### Key Discovered Association Rules (Highlights)

| Antecedent ($A$) | Consequent ($B$) | Support | Confidence | Lift | Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Spaghetti, Mineral Water** | **Pancakes** | 0.0115 | 19.20% | **2.02** | Customers buying spaghetti & mineral water are twice as likely to buy pancakes. |
| **Pancakes, Mineral Water** | **Spaghetti** | 0.0115 | 33.99% | **1.95** | Strong meal-prep combo (34% confidence). |
| **Avocado** | **Mineral Water** | 0.0115 | 34.54% | **1.45** | Healthy food enthusiasts pair avocado frequently with mineral water. |
| **Cake** | **Burgers** | 0.0115 | 14.14% | **1.62** | Dessert + fast food combo association. |

---

## 💡 Actionable Recommendations

1. **Strategic Product Bundling**:
   * Create discount bundles pairing high-lift items (e.g., *Spaghetti + Mineral Water + Pancakes* meal kit).
2. **Store Layout & Shelf Placement Optimization**:
   * Place high-anchor items like **Mineral Water** towards the back of aisles, with high-lift items (like **Avocado**, **Ground Beef**, **Spaghetti**) placed along the route to maximize impulse purchases.
3. **Digital Recommendation Engines**:
   * Configure e-commerce "Frequently Bought Together" widgets triggered when users add *Spaghetti* or *Pancakes* to their digital carts.
4. **Targeted Cross-Promotions**:
   * Issue personalized digital coupons for *Burgers* when a customer purchases *Cake* or *French Fries*.

---

## 💻 Prerequisites & Installation

To run the notebook locally, ensure you have Python 3.8+ installed along with the following libraries:

```bash
# Install core data science and mining libraries
pip install pandas numpy matplotlib seaborn mlxtend scikit-learn jupyter
```

---

## 🚀 How to Run the Notebook

### Option A: Local Jupyter Environment
1. Clone or download this repository.
2. Navigate to the project directory:
   ```bash
   cd path/to/chorot_AR
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Market_Basket_Association_Rules.ipynb
   ```
4. Run all cells sequentially (`Menu -> Cell -> Run All`).

### Option B: VS Code / Google Colab
* Open [`Market_Basket_Association_Rules.ipynb`](Market_Basket_Association_Rules.ipynb) directly in VS Code with the Jupyter extension installed, or upload to Google Colab along with `Market_Basket_Optimisation.csv`.

---

## 🔭 Future Scope

- [ ] **FP-Growth Algorithm Implementation**: Compare performance execution time against Apriori on larger transaction datasets.
- [ ] **Interactive Visualizations**: Implement dynamic network graphs using `networkx` or `pyvis` to visually map relationships between antecedents and consequents.
- [ ] **Web Dashboard**: Build a Streamlit app enabling store managers to dynamically tweak `min_support` and `min_confidence` thresholds.

---

## 📄 License & Acknowledgments

* **Dataset Source**: Retail Market Basket Optimization dataset.
* **Tools Used**: `scikit-learn`, `mlxtend` (Machine Learning Extensions by Sebastian Raschka), `pandas`, `seaborn`.
