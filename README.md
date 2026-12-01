# TrustFlow --- Graph-Based Financial Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Status](https://img.shields.io/badge/Project-In%20Development-orange)
![Domain](https://img.shields.io/badge/Domain-Financial%20Fraud%20Detection-green)
![Graph](https://img.shields.io/badge/Graph-NetworkX-lightblue)
![Dataset](https://img.shields.io/badge/Dataset-PaySim-informational)

**TrustFlow** is a graph-based financial fraud detection project that
analyzes financial transactions, account relationships, transaction
patterns, and network behaviour to identify potentially suspicious
activities.

Unlike traditional transaction analysis, which primarily examines
individual transactions, TrustFlow explores relationships between
accounts to understand how money moves through a financial network.

The project uses transaction data from the PaySim synthetic financial
dataset and combines data analysis, graph theory, and machine learning
as the foundation for a more comprehensive fraud detection system.

> **Project status:** Under active development. Transaction analysis,
> graph construction, and foundational graph analytics have been
> implemented. Advanced fraud detection models and further risk analysis
> are planned.

------------------------------------------------------------------------

## Table of Contents

1.  [Project Overview](#1-project-overview)
2.  [Problem Statement](#2-problem-statement)
3.  [Project Objectives](#3-project-objectives)
4.  [How TrustFlow Works](#4-how-trustflow-works)
5.  [Dataset](#5-dataset)
6.  [Technology Stack](#6-technology-stack)
7.  [Project Structure](#7-project-structure)
8.  [Implemented Features](#8-implemented-features)
9.  [Graph Theory in TrustFlow](#9-graph-theory-in-trustflow)
10. [Installation](#10-installation)
11. [Configuration](#11-configuration)
12. [Usage](#12-usage)
13. [Understanding the Analysis
    Results](#13-understanding-the-analysis-results)
14. [Fraud Detection Approach](#14-fraud-detection-approach)
15. [Visualizations](#15-visualizations)
16. [Future Roadmap](#16-future-roadmap)
17. [Contributing](#17-contributing)
18. [Code of Conduct](#18-code-of-conduct)
19. [License](#19-license)
20. [Support](#20-support)
21. [Changelog](#21-changelog)

------------------------------------------------------------------------

## 1. Project Overview

Financial fraud can involve multiple accounts, repeated transactions,
and complex money-transfer relationships. A transaction may appear
legitimate when examined individually, while the relationships around it
may reveal suspicious behaviour.

TrustFlow represents financial transactions as a graph:

-   **Nodes** represent financial accounts.
-   **Edges** represent transactions between accounts.
-   **Edge direction** represents the direction in which money moves.
-   **Edge attributes** store transaction details such as amount, type,
    time step, and fraud label.

This representation makes it possible to study individual transactions
and the wider financial network.

## 2. Problem Statement

Traditional fraud detection systems often focus on individual
transactions and predefined rules. This can make it difficult to
identify patterns involving:

-   Multiple accounts working together.
-   Unusual transaction relationships.
-   Rapid movement of money between accounts.
-   Accounts receiving funds from many different sources.
-   Suspicious transaction sequences.
-   Unusual changes in account behaviour.

TrustFlow explores graph-based analysis to understand account
connectivity, transaction flows, and financial behaviour.

## 3. Project Objectives

1.  Analyse financial transaction data.
2.  Build a directed and weighted transaction graph.
3.  Identify important accounts based on graph connectivity.
4.  Study relationships between senders and recipients.
5.  Analyse transaction amounts and financial flows.
6.  Identify unusual account and network behaviour.
7.  Develop graph-based features for fraud detection.
8.  Explore machine learning approaches for account and transaction risk
    assessment.
9.  Build a foundation for analysing larger transaction networks.

## 4. How TrustFlow Works

``` mermaid
flowchart TD
    A[PaySim Dataset] --> B[Data Loading]
    B --> C[Data Cleaning and Validation]
    C --> D[Transaction Analysis]
    C --> E[Graph Construction]
    D --> F[Transaction Features]
    E --> G[Graph Analysis]
    G --> H[Account-Level Graph Features]
    F --> I[Feature Engineering]
    H --> I
    I --> J[Future ML Models]
    J --> K[Fraud Risk Assessment]
```

  -----------------------------------------------------------------------
  Stage                               Description
  ----------------------------------- -----------------------------------
  Data loading                        Loads transaction records

  Data validation                     Checks transaction data quality

  Transaction analysis                Examines amounts, types, and
                                      balances

  Graph construction                  Converts transactions into a graph

  Graph analysis                      Studies account relationships and
                                      connectivity

  Feature engineering                 Creates numerical features

  Machine learning                    Planned fraud detection models

  Risk assessment                     Planned identification and ranking
                                      of suspicious activity
  -----------------------------------------------------------------------

## 5. Dataset

TrustFlow currently uses the **PaySim synthetic financial dataset**.
PaySim simulates mobile-money transactions and fraudulent activities.

### Dataset columns

  Column             Description
  ------------------ --------------------------------------
  `step`             Time step of the transaction
  `type`             Transaction type
  `amount`           Transaction amount
  `nameOrig`         Sender account identifier
  `oldbalanceOrg`    Sender balance before transaction
  `newbalanceOrig`   Sender balance after transaction
  `nameDest`         Recipient account identifier
  `oldbalanceDest`   Recipient balance before transaction
  `newbalanceDest`   Recipient balance after transaction
  `isFraud`          Fraud indicator
  `isFlaggedFraud`   Existing system fraud flag

Transaction types include `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, and
`TRANSFER`.

The dataset exploration performed during development identified
approximately 6.36 million transaction records. The initial graph
implementation uses a sample of 100 transactions to verify graph
construction and analysis functionality.

> The 100-transaction graph is an experimental sample, not the final
> graph used for fraud detection.

**Dataset source:** [PaySim on
Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

The dataset is not assumed to be included in this repository. Download
it separately and place it in the location expected by the project's
data-loading code.

## 6. Technology Stack

  Technology         Purpose
  ------------------ ---------------------------------
  Python             Main programming language
  Pandas             Data loading and manipulation
  NumPy              Numerical operations
  NetworkX           Graph construction and analysis
  Matplotlib         Data visualization
  Seaborn            Statistical visualization
  Scikit-learn       Planned machine learning
  Jupyter Notebook   Experimental analysis
  Git and GitHub     Version control

Some libraries listed above are intended for future development and may
not yet be used by every module.

## 7. Project Structure

The following is an intended structure. Update it to match the actual
repository before publishing.

``` text
TrustFlow/
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── data/
│   │   └── consolidated/
│   │       └── transaction_analysis.py
│   ├── graph/
│   │   ├── graph_builder.py
│   │   └── graph_analysis.py
│   ├── features/
│   ├── models/
│   └── visualization/
├── tests/
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

### Main modules

**`transaction_analysis.py`**

Performs exploratory transaction analysis, including amount
distributions, fraud versus non-fraud comparisons, transaction-type
analysis, and balance consistency checks.

**`graph_builder.py`**

Converts transaction records into a directed multigraph. Accounts are
nodes, and each transaction is represented by an edge with transaction
attributes.

**`graph_analysis.py`**

Performs graph analytics, including in-degree, out-degree, degree
centrality, connected components, component size distribution, and
weighted transaction analysis.

## 8. Implemented Features

### Transaction analysis

-   Overall transaction amount statistics.
-   Mean, median, minimum, and maximum transaction amounts.
-   Fraud versus non-fraud transaction comparisons.
-   Transaction-type analysis.
-   Transaction amount percentiles.
-   Balance consistency analysis.
-   Zero-value transaction analysis.

### Transaction graph construction

-   Account nodes.
-   Directed transaction edges.
-   Multigraph support for multiple transactions between the same
    accounts.
-   Transaction amount, type, time step, and fraud label stored as edge
    attributes.

### Graph analysis

  -----------------------------------------------------------------------
  Feature                             Purpose
  ----------------------------------- -----------------------------------
  In-degree                           Counts incoming transactions

  Out-degree                          Counts outgoing transactions

  Unique senders                      Counts distinct sending accounts

  Unique recipients                   Counts distinct receiving accounts

  In-degree centrality                Measures normalized incoming
                                      connectivity

  Out-degree centrality               Measures normalized outgoing
                                      connectivity

  Weakly connected components         Identifies connected account groups

  Component size distribution         Measures connected group sizes

  Total incoming amount               Calculates total money received

  Total outgoing amount               Calculates total money sent

  Average incoming amount             Calculates average received amount

  Average outgoing amount             Calculates average sent amount

  Highest transaction amount          Finds the largest individual
                                      transaction involving an account
  -----------------------------------------------------------------------

## 9. Graph Theory in TrustFlow

A **graph** is a mathematical structure made up of nodes and edges. In
TrustFlow, nodes are accounts and edges are transactions.

### Directed graph

A directed graph has edges with a direction.

``` text
Account A ──────> Account B
```

This represents a transaction from Account A to Account B.

### Weighted graph

A weighted graph assigns a numerical value to an edge.

``` text
Account A ── 5000 ──> Account B
```

The weight represents the transaction amount.

### Multigraph

A multigraph allows multiple edges between the same pair of nodes.

``` text
Account A ── 1000 ──> Account B
Account A ── 2000 ──> Account B
Account A ── 3000 ──> Account B
```

Each transaction can be retained separately.

### Connected components

Connected components identify groups of accounts connected through
transaction relationships. TrustFlow uses weakly connected components,
which ignore edge direction when grouping accounts.

### Degree centrality

Degree centrality measures an account's connectivity relative to the
other accounts in the graph. These metrics provide a foundation for
graph-based feature engineering.

## 10. Installation

### Prerequisites

-   Python 3.10 or later.
-   Git.
-   pip.
-   A code editor such as Visual Studio Code.
-   The PaySim dataset.

### Step 1: Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd TrustFlow
```

Replace the placeholder with the actual repository URL.

### Step 2: Create a virtual environment

``` bash
python -m venv .venv
```

### Step 3: Activate the environment

Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

``` cmd
.venv\Scripts\activate.bat
```

Linux/macOS:

``` bash
source .venv/bin/activate
```

### Step 4: Install dependencies

If `requirements.txt` is available:

``` bash
pip install -r requirements.txt
```

The core libraries for the currently implemented transaction and graph
analysis include:

``` bash
pip install pandas numpy networkx matplotlib seaborn
```

Add further dependencies to `requirements.txt` as new modules are
implemented.

### Step 5: Prepare the dataset

1.  Download the PaySim dataset.
2.  Extract the CSV file.
3.  Place it in the expected raw-data directory.
4.  Check that the filename and path match the current data-loading
    code.

### Step 6: Verify installation

``` bash
python -c "import pandas, networkx, numpy; print('TrustFlow dependencies installed successfully')"
```

## 11. Configuration

The current workflow uses local Python modules and dataset paths.

Recommended data organization:

``` text
data/
├── raw/
│   └── paysim.csv
└── processed/
```

The actual filename and location must match the current implementation.

### Recommended `.gitignore`

``` gitignore
# Python cache
__pycache__/
*.py[cod]

# Virtual environments
.venv/
venv/

# Jupyter
.ipynb_checkpoints/

# Dataset files
data/raw/*.csv
data/processed/*.csv

# Environment variables
.env

# IDE
.vscode/
.idea/

# Operating system
.DS_Store
Thumbs.db
```

Do not upload private credentials, sensitive financial records, or large
raw datasets to the repository.

## 12. Usage

Run commands from the project root directory.

### Run transaction analysis

``` bash
python -u src/data/consolidated/transaction_analysis.py
```

This performs exploratory analysis of transaction amounts, transaction
types, fraud labels, and account balances.

### Build the transaction graph

``` bash
python -u src/graph/graph_builder.py
```

This constructs the transaction graph and displays a summary of its
nodes, edges, and connections.

### Run graph analysis

Recommended module execution:

``` bash
python -m src.graph.graph_analysis
```

Alternatively:

``` bash
python src/graph/graph_analysis.py
```

The graph analysis module displays total accounts and transactions, top
accounts by incoming and outgoing transactions, degree centrality,
connected components, component size distribution, and weighted
transaction metrics.

### Command-line options

The current scripts use their internal configuration and do not yet
expose a dedicated command-line argument interface.

## 13. Understanding the Analysis Results

### Transaction analysis

Provides statistical information about transaction amounts, fraud and
non-fraud distributions, transaction types, and balance differences.

### Graph analysis

Provides information about account relationships. An example output from
the initial sample is:

``` text
===== GRAPH ANALYSIS SUMMARY =====

Total accounts: 189
Total transactions: 100

===== CONNECTED COMPONENT ANALYSIS =====

Total connected components: 89
```

These values represent the current 100-transaction sample.

### Weighted transaction analysis

Ranks accounts by total incoming and outgoing amounts and by their
highest individual transaction amount. This helps distinguish accounts
with similar connectivity but different financial activity.

> High transaction amounts, high degree, or large connected components
> do not independently prove fraudulent activity. These metrics are
> signals for further investigation, not proof of fraud.

## 14. Fraud Detection Approach

TrustFlow is designed to explore fraud detection using multiple sources
of information.

### Transaction-level analysis

Potential inputs include transaction amount, transaction type, time
step, sender balance changes, and recipient balance changes.

### Account-level analysis

Potential features include incoming and outgoing transaction frequency,
total incoming and outgoing amounts, average transaction amount, unique
sender count, and unique recipient count.

### Graph-level analysis

Potential features include degree centrality, account connectivity,
connected component membership, neighbourhood transaction patterns, and
transaction flows.

### Planned model development

**Recipient Risk Assessment:** Explore whether graph relationships and
transaction history can help identify recipients associated with
suspicious financial activity.

**Account Takeover Detection:** Explore whether changes in account
transaction behaviour and network relationships can help identify
potentially compromised accounts.

These are research directions, not completed or validated models.

## 15. Visualizations

Planned visualizations include:

-   Transaction network graphs.
-   Account connectivity visualizations.
-   Transaction amount distribution charts.
-   Fraud versus non-fraud comparisons.
-   Connected component visualizations.
-   Account-level risk visualizations.

Traditional charts such as bar charts, histograms, and line charts will
complement network graphs. Screenshots and sample outputs will be added
as visualization modules mature.

## 16. Future Roadmap

### Phase 1 --- Data Exploration

-   [x] Load transaction data.
-   [x] Analyze transaction amounts.
-   [x] Compare fraudulent and legitimate transactions.
-   [x] Analyze transaction types.
-   [x] Perform balance consistency analysis.

### Phase 2 --- Graph Construction

-   [x] Create account nodes.
-   [x] Create transaction edges.
-   [x] Implement directed graph construction.
-   [x] Implement multigraph construction.
-   [x] Store transaction attributes.

### Phase 3 --- Graph Analysis

-   [x] Calculate in-degree.
-   [x] Calculate out-degree.
-   [x] Calculate degree centrality.
-   [x] Identify connected components.
-   [x] Analyze component size distribution.
-   [x] Calculate weighted transaction metrics.

### Phase 4 --- Advanced Graph Analytics

-   [ ] Transaction-type analysis at account level.
-   [ ] Temporal graph analysis.
-   [ ] Neighbourhood-based account analysis.
-   [ ] Advanced network metrics.
-   [ ] Suspicious transaction flow analysis.
-   [ ] Large-scale graph processing.

### Phase 5 --- Feature Engineering

-   [ ] Combine transaction and graph features.
-   [ ] Develop account-level behavioural features.
-   [ ] Develop temporal features.
-   [ ] Validate feature quality.
-   [ ] Prevent data leakage.

### Phase 6 --- Machine Learning

-   [ ] Establish baseline fraud detection models.
-   [ ] Experiment with classification algorithms.
-   [ ] Evaluate precision, recall, and F1-score.
-   [ ] Address class imbalance.
-   [ ] Investigate graph-based machine learning.
-   [ ] Evaluate performance on unseen data.

### Phase 7 --- Product Development

-   [ ] Develop a fraud monitoring interface.
-   [ ] Visualize suspicious account relationships.
-   [ ] Implement account risk scoring.
-   [ ] Develop investigation and reporting capabilities.

## 17. Contributing

Contributions, suggestions, bug reports, and improvements are welcome.

### Contribution process

1.  Fork the repository.
2.  Create a new branch.
3.  Make your changes.
4.  Test your implementation.
5.  Commit your changes with a meaningful message.
6.  Push your branch.
7.  Open a Pull Request.

Example:

``` bash
git checkout -b feature/graph-improvements
git add .
git commit -m "Add graph analysis improvements"
git push origin feature/graph-improvements
```

A Pull Request should include a clear description, the problem being
addressed, implementation details, tests performed, and screenshots or
sample output when applicable.

Keep contributions focused. Avoid committing large datasets, virtual
environments, or generated files.

## 18. Code of Conduct

All contributors are expected to maintain a respectful and professional
environment.

-   Communicate respectfully.
-   Welcome constructive feedback.
-   Avoid harassment or discrimination.
-   Provide clear issue reports.
-   Respect project maintainers and other contributors.

## 19. License

A license has not yet been specified for this project.

Before publishing the repository as an open-source project, select an
appropriate license and add its complete text to the `LICENSE` file. Do
not claim that the project is MIT-licensed or otherwise licensed until
that decision has been made.

## 20. Support

For questions, suggestions, or bug reports:

-   Open an issue in the GitHub repository.
-   Include the error message and relevant execution details.
-   Describe the expected behaviour.
-   Include reproducible steps whenever possible.

Use GitHub Discussions for project-related conversations if that feature
is enabled.

## 21. Changelog

### Initial Development Version

**Data Analysis** - Implemented transaction amount analysis. -
Implemented fraud and non-fraud comparisons. - Implemented
transaction-type analysis. - Implemented balance consistency analysis.

**Graph Construction** - Implemented directed transaction graph
construction. - Implemented multigraph support. - Added transaction
attributes to graph edges.

**Graph Analysis** - Implemented in-degree and out-degree analysis. -
Implemented degree centrality. - Implemented weakly connected component
analysis. - Implemented component size distribution. - Implemented
weighted transaction analysis.

**Current development stage:** Foundational transaction and graph
analysis.

------------------------------------------------------------------------

## Project Vision

TrustFlow aims to move beyond analysing transactions individually and
towards understanding the relationships and behavioural patterns that
exist across financial networks.

By combining transaction analytics, graph theory, and machine learning,
the project seeks to establish a foundation for identifying potentially
suspicious financial activities through network-aware analysis.

**TrustFlow --- Understanding the flow. Identifying the risk.**
