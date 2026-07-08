# READMEAI - Repository Analysis

## Project: Prices Predictor System

**Purpose**: End-to-end ML pipeline for predicting housing prices using the Ames Housing dataset.

---

## What's USEFUL

### Core Pipeline Architecture
| Component | Value |
|-----------|-------|
| `pipelines/training_pipeline.py` | Complete end-to-end ML pipeline (ingestion → cleaning → feature eng → outlier removal → split → train → evaluate) |
| `pipelines/deployment_pipeline.py` | CI/CD-style continuous deployment + inference pipeline |
| `src/` modules | Clean Strategy/Factory pattern implementations for reusable ML components |

### Experiment Tracking
- **MLflow integration** (`mlruns/`, `model_building_step.py`) - Proper experiment tracking with autologging
- **Config-driven** (`config.yaml`) - Model metadata management

### Exploratory Data Analysis
- `analysis/EDA.ipynb` - Comprehensive Jupyter notebook with univariate, bivariate, multivariate analysis
- `analysis/analyze_src/` - Modular analysis scripts (missing values, correlation heatmaps)

### Design Pattern Examples
- `explanations/` - Educational implementations of Factory, Strategy, and Template Method patterns

### Data
- `data/archive.zip` / `extracted_data/AmesHousing.csv` - Ready-to-use Ames Housing dataset

---

## What's NOT USEFUL

### Hardcoded Paths (BROKEN)
```
pipelines/training_pipeline.py:22
file_path="/Users/ayushsingh/Desktop/end-to-end-production-grade-projects/..."
```
**Must fix**: Use relative path or environment variable.

### Dead Code
- `src/model_evaluator.py` - ~115 lines of commented-out statsmodels code at top. Delete it.

### macOS Metadata
- `.DS_Store` files scattered in tree. Add to `.gitignore`.

### Data Loss Bug
- `steps/outlier_detection_step.py` - Uses `select_dtypes(include=[int, float])` which **drops all categorical columns** silently. Returns incomplete dataframe.

### Missing Documentation
- No README, no setup instructions, no usage guide.

---

## Tech Stack

| Component | Version |
|-----------|---------|
| ZenML | 0.64.0 |
| MLflow | 2.15.1 |
| scikit-learn | (latest) |
| pandas, numpy | (latest) |

---

## DESIGN PATTERNS EXPLAINED

This project uses **3 major design patterns**. Here's what they are, why they're useful, and how they're implemented.

---

### 1. FACTORY PATTERN

**File**: `src/ingest_data.py`

#### What It Is (Simple Explanation)
A Factory is like a **restaurant kitchen**. You don't go into the kitchen and cook your own meal - you order from a menu, and the kitchen (factory) decides which chef cooks what. You just say "I want Espresso" and the factory gives you an Espresso maker.

In code: Instead of you writing `if file_extension == ".zip": ZipDataIngestor()`, the Factory class handles that "if/else" logic for you. You just call `Factory.get_data_ingestor(".zip")` and it returns the right object.

#### Why It's Useful
- **Decoupling**: The code that USES the ingestor doesn't need to know HOW to create it
- **Extensibility**: Add support for new file types (e.g., `.csv`, `.parquet`) by adding ONE new class and updating the factory - without changing any code that uses it
- **Testing**: Easy to mock in tests

#### How It's Implemented Here

```python
# STEP 1: Create an "Abstract Product" - this defines WHAT any data ingestor MUST be able to do
# Think of this as the "job description" for any data ingestor
class DataIngestor(ABC):
    @abstractmethod
    def ingest(self, file_path: str) -> pd.DataFrame:
        """Every data ingestor MUST implement this method"""
        pass

# STEP 2: Create "Concrete Products" - these are the ACTUAL implementations
# Each one knows how to handle ONE specific file type
class ZipDataIngestor(DataIngestor):
    def ingest(self, file_path: str) -> pd.DataFrame:
        # This ONLY knows how to handle .zip files
        # It extracts the zip, finds the CSV inside, and returns a DataFrame
        with zipfile.ZipFile(file_path, "r") as zip_ref:
            zip_ref.extractall("extracted_data")
        # ... reads CSV and returns DataFrame

# STEP 3: Create the "Factory" - this is the smart dispatcher
# It looks at what you ask for and gives you the right product
class DataIngestorFactory:
    @staticmethod  # Static means you call it like: DataIngestorFactory.get_data_ingestor(".zip")
    def get_data_ingestor(file_extension: str) -> DataIngestor:
        if file_extension == ".zip":
            return ZipDataIngestor()  # Factory "builds" the right ingestor for you
        else:
            raise ValueError(f"No ingestor available for: {file_extension}")

# STEP 4: Client code (code that uses the factory)
# The client doesn't know OR care which specific ingestor was returned
file_extension = ".zip"
data_ingestor = DataIngestorFactory.get_data_ingestor(file_extension)  # Returns ZipDataIngestor
df = data_ingestor.ingest("data/archive.zip")  # Works with any DataIngestor
```

#### How to Add Support for a New File Type (e.g., .csv)

```python
# 1. Create new class:
class CsvDataIngestor(DataIngestor):
    def ingest(self, file_path: str) -> pd.DataFrame:
        return pd.read_csv(file_path)

# 2. Update factory:
class DataIngestorFactory:
    @staticmethod
    def get_data_ingestor(file_extension: str) -> DataIngestor:
        if file_extension == ".zip":
            return ZipDataIngestor()
        elif file_extension == ".csv":      # <-- NEW
            return CsvDataIngestor()          # <-- NEW
        else:
            raise ValueError(f"No ingestor for: {file_extension}")

# 3. Done! Now this works:
data_ingestor = DataIngestorFactory.get_data_ingestor(".csv")
df = data_ingestor.ingest("data/houses.csv")
```

---

### 2. STRATEGY PATTERN

**Files**: `src/handle_missing_values.py`, `src/feature_engineering.py`, `src/outlier_detection.py`, `src/data_splitter.py`, `src/model_building.py`, `src/model_evaluator.py`

#### What It Is (Simple Explanation)
Imagine you're playing a game and your character can switch between weapons (sword, bow, magic staff). The **weapon doesn't change who the character is** - the character is the same, but how they ATTACK changes based on which weapon they have equipped.

Strategy Pattern lets you **swap algorithms/behaviors at runtime** without changing the code that uses them.

#### Why It's Useful
- **Flexibility**: Change behavior on-the-fly (e.g., drop missing values vs fill missing values)
- **Open/Closed Principle**: Add new strategies WITHOUT modifying existing code
- **Single Responsibility**: Each strategy handles ONE thing well
- **Testing**: Easy to test each strategy in isolation

#### How It's Implemented Here (Missing Values Example)

```python
# STEP 1: Define the "Strategy Interface" - this is the contract ALL strategies must follow
# Think of this as the "weapon slot" - any weapon can be equipped here
class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        """Every missing value strategy MUST implement this"""
        pass

# STEP 2: Create "Concrete Strategies" - these are the DIFFERENT algorithms
# Each strategy implements the SAME interface but does something different

# Strategy A: DROP rows/columns with missing values
class DropMissingValuesStrategy(MissingValueHandlingStrategy):
    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna()  # Simple - just remove rows with NaN

# Strategy B: FILL missing values with mean/median
class FillMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, method="mean"):
        self.method = method  # Can be "mean", "median", "mode", or "constant"

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.method == "mean":
            numeric_cols = df.select_dtypes(include="number").columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        return df

# STEP 3: Create the "Context" - this is the character that HOLDS and USES the strategy
# The context doesn't know OR care which specific strategy is active
class MissingValueHandler:
    def __init__(self, strategy: MissingValueHandlingStrategy):
        # We "inject" the strategy from the outside - this is called "Dependency Injection"
        self._strategy = strategy

    def set_strategy(self, strategy: MissingValueHandlingStrategy):
        # This lets us SWAP strategies at runtime!
        self._strategy = strategy

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        # The context just delegates to whichever strategy is currently active
        return self._strategy.handle(df)

# STEP 4: Client code - the client decides WHICH strategy to use
# The pipeline code doesn't change whether we drop or fill!

# Scenario 1: We want to DROP
handler = MissingValueHandler(DropMissingValuesStrategy())
df_clean = handler.handle_missing_values(df)

# Scenario 2: We want to FILL (just SWAP the strategy - no code changes needed!)
handler.set_strategy(FillMissingValuesStrategy(method="mean"))
df_clean = handler.handle_missing_values(df)
```

#### Real Pipeline Usage (from `pipelines/training_pipeline.py`)

```python
# In the actual training pipeline, this is how Strategy Pattern is used:
# The pipeline doesn't hardcode "use mean" or "use median" - it receives the strategy
# from configuration, making it flexible and configurable.

missing_value_handler = MissingValueHandler(config.strategy)  # Strategy injected!
df_clean = missing_value_handler.handle_missing_values(df)
```

#### How to Add a New Strategy (e.g., Interpolation)

```python
# 1. Create new class following the same interface:
class InterpolateMissingValuesStrategy(MissingValueHandlingStrategy):
    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.interpolate()  # Pandas has built-in interpolation

# 2. Done! You can NOW use it like this:
handler = MissingValueHandler(InterpolateMissingValuesStrategy())
df_clean = handler.handle_missing_values(df)
```

#### Where Strategy Pattern is Used in This Project

| Module | Strategies Available |
|--------|---------------------|
| `handle_missing_values.py` | DropMissingValuesStrategy, FillMissingValuesStrategy |
| `feature_engineering.py` | LogTransformation, StandardScaling, MinMaxScaling, OneHotEncoding |
| `outlier_detection.py` | ZScoreOutlierStrategy, IQROutlierStrategy |
| `data_splitter.py` | RandomSplitStrategy, StratifiedSplitStrategy |
| `model_building.py` | LinearRegressionStrategy, RidgeRegressionStrategy, etc. |
| `model_evaluator.py` | MSEEvaluationStrategy, R2EvaluationStrategy |

---

### 3. TEMPLATE METHOD PATTERN

**File**: `analysis/analyze_src/missing_values_analysis.py`

#### What It Is (Simple Explanation)
Think of a recipe for cooking a meal:
1. Prepare ingredients
2. Cook
3. Serve

The **recipe template** defines the STEPS (1, 2, 3) but each cook decides HOW to actually do each step (grill vs bake vs fry).

Template Method Pattern defines the **SKELETON of an algorithm** in a base class, but lets subclasses **override specific steps** without changing the overall algorithm structure.

#### Why It's Useful
- **Code Reuse**: Common structure defined once in base class
- **Consistency**: All subclasses follow the same high-level steps
- **Extensibility**: Change HOW steps are done without changing WHAT steps are done
- **Control**: The base class controls the flow; subclasses customize pieces

#### How It's Implemented Here

```python
# STEP 1: Create the "Abstract Base Class" with the TEMPLATE METHOD
# The template method (analyze) defines the FIXED ORDER of steps
# Each step is marked abstract so subclasses MUST implement them
class MissingValuesAnalysisTemplate(ABC):
    # This is the "TEMPLATE METHOD" - it defines the fixed algorithm skeleton
    def analyze(self, df: pd.DataFrame):
        """
        This method defines the FIXED ORDER of operations:
        1. First identify missing values
        2. Then visualize them

        Subclasses CANNOT change this order - it's enforced by the base class.
        But they CAN change HOW each step is performed.
        """
        self.identify_missing_values(df)      # Step 1 - defined by subclass
        self.visualize_missing_values(df)     # Step 2 - defined by subclass

    # Abstract methods - each subclass MUST implement these
    @abstractmethod
    def identify_missing_values(self, df: pd.DataFrame):
        """HOW to identify missing values - decided by subclass"""
        pass

    @abstractmethod
    def visualize_missing_values(self, df: pd.DataFrame):
        """HOW to visualize missing values - decided by subclass"""
        pass

# STEP 2: Create a "Concrete Class" that implements the template
# This subclass defines HOW each step is actually performed
class SimpleMissingValuesAnalysis(MissingValuesAnalysisTemplate):
    def identify_missing_values(self, df: pd.DataFrame):
        # CUSTOM implementation: print missing value counts
        missing = df.isnull().sum()
        print(missing[missing > 0])

    def visualize_missing_values(self, df: pd.DataFrame):
        # CUSTOM implementation: show a heatmap
        sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
        plt.show()

# STEP 3: Client code - just call the template method
# Client doesn't control the flow - the TEMPLATE does
analyzer = SimpleMissingValuesAnalysis()
analyzer.analyze(df)  # Always runs: identify THEN visualize - order is guaranteed!
```

#### How This Differs from Strategy Pattern

| Aspect | Strategy Pattern | Template Method Pattern |
|--------|-----------------|------------------------|
| **Mechanism** | Composition (has-a) | Inheritance (is-a) |
| **Flexibility** | Swap entire strategy object | Override specific steps |
| **Control** | Client holds strategy, calls it | Base class controls flow |
| **When to use** | Swap algorithms freely at runtime | Enforce a fixed process, customize steps |

**Analogy**:
- **Strategy**: You walk into a store and choose a pre-built "weapon" to equip
- **Template Method**: You buy a recipe book that says "always prep → cook → serve", but you decide the specific ingredients

#### How to Add a New Analysis Type

```python
# Create new subclass - just implement the abstract methods
class AdvancedMissingValuesAnalysis(MissingValuesAnalysisTemplate):
    def identify_missing_values(self, df: pd.DataFrame):
        # New implementation: calculate percentage instead of count
        missing_pct = (df.isnull().sum() / len(df)) * 100
        print(missing_pct[missing_pct > 0])

    def visualize_missing_values(self, df: pd.DataFrame):
        # New implementation: different visualization
        missing_pct = (df.isnull().sum() / len(df)) * 100
        missing_pct.plot(kind="bar")
        plt.show()

# Works automatically - analyze() still runs in same order!
analyzer = AdvancedMissingValuesAnalysis()
analyzer.analyze(df)  # Same order: identify → visualize
```

---

## Quick Assessment

**Good**: Clean separation of concerns, design patterns, experiment tracking, EDA.

**Bad**: Hardcoded paths, dead code, categorical data loss bug, zero docs.

**Verdict**: Solid learning project / starter template for production ML. Fix the hardcoded path and outlier detection bug before using.
