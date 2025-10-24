# 🎯 Lotto Prediction Engine

**Statistical Learning Experiment for Philippine PCSO 6-Ball Draws**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Experimental-orange)](https://github.com)

> ⚠️ **IMPORTANT DISCLAIMER**: This is a **statistical learning experiment** and **NOT a gambling tool**. The goal is to test if any statistical or machine learning model can outperform pure randomness in predicting lottery outcomes. Do NOT use this for actual gambling purposes.

## 🎯 Project Overview

This project implements a comprehensive machine learning pipeline to analyze Philippine PCSO (Philippine Charity Sweepstakes Office) 6-ball lottery draws. The experiment tests whether historical patterns can provide any predictive capability beyond pure randomness.

### Supported Game Types
- **6/42** - Lotto 6/42
- **6/45** - Mega Lotto 6/45  
- **6/49** - Grand Lotto 6/49
- **6/55** - Super Lotto 6/55
- **6/58** - Ultra Lotto 6/58

### Research Questions
1. Can historical frequency patterns predict future draws?
2. Do Markov chains reveal transition patterns in ball sequences?
3. Can machine learning models identify non-random patterns?
4. How do different prediction strategies compare to pure randomness?

## 🏗️ Architecture

```
lotto-predictor/
├── scripts/                    # Data collection and processing
│   ├── scrape_pcso.py         # Web scraping for historical data
│   ├── clean_data.py          # Data validation and cleaning
│   └── feature_engineering.py # ML feature creation
├── models/                     # Prediction models
│   ├── baseline_random.py     # Random baseline
│   ├── frequency_model.py     # Frequency-based predictions
│   ├── markov_model.py        # Markov chain model
│   ├── ml_model.py           # Machine learning models
│   └── deep_model.py         # Deep learning (LSTM/GRU)
├── utils/                      # Utilities and evaluation
│   ├── metrics.py            # Performance metrics
│   ├── visualization.py     # Charts and dashboards
│   └── logger.py             # Experiment logging
├── notebooks/                  # Interactive analysis
│   └── analysis.ipynb        # Jupyter notebook for exploration
├── data/                      # Data storage
│   ├── raw/                  # Scraped data
│   └── processed/            # Cleaned data
├── logs/                      # Experiment logs
├── main.py                    # Main pipeline orchestrator
└── requirements.txt           # Python dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd lotto-predictor

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Collection

```bash
# Collect historical data for all game types
python main.py --collect-data

# Or collect data for specific game type
python -c "
from scripts.scrape_pcso import PCSOScraper
scraper = PCSOScraper()
scraper.scrape_all_games(days_back=365)
"
```

### 3. Run Full Pipeline

```bash
# Run complete analysis pipeline
python main.py --full-pipeline

# Run daily prediction experiment
python main.py --daily

# Evaluate models only (skip data collection)
python main.py --evaluate-only
```

### 4. Interactive Analysis

```bash
# Launch Jupyter notebook
jupyter notebook notebooks/analysis.ipynb
```

## 🤖 Models Implemented

### 1. Baseline Random Model
- **Purpose**: Theoretical baseline using pure randomness
- **Method**: Uniform random sampling without replacement
- **Use**: Comparison standard for all other models

### 2. Frequency Model
- **Purpose**: Historical frequency-based predictions
- **Method**: Weighted random sampling based on ball frequency
- **Strategies**: Top frequent, weighted random, mixed approach

### 3. Markov Model
- **Purpose**: Sequence transition pattern analysis
- **Method**: 1st and 2nd order Markov chains
- **Features**: Ball-to-ball transition probabilities

### 4. Machine Learning Model
- **Purpose**: Pattern recognition using classic ML
- **Algorithms**: RandomForest, LogisticRegression
- **Features**: Frequencies, streaks, intervals, rolling statistics

### 5. Deep Learning Model
- **Purpose**: Sequence learning with neural networks
- **Architectures**: LSTM, GRU, SimpleRNN
- **Features**: Sequential pattern recognition

## 📊 Evaluation Metrics

### Accuracy Metrics
- **Average Matches**: Mean correct balls per prediction
- **Perfect Matches**: Exact 6/6 predictions
- **Partial Success Rate**: Predictions with 3+ matches
- **Match Distribution**: Histogram of match counts

### Comparative Analysis
- **Baseline Comparison**: Improvement over random
- **Statistical Significance**: Chi-square and Z-tests
- **Confidence Intervals**: Uncertainty quantification
- **Effect Size**: Practical significance measurement

### Diversity Metrics
- **Prediction Uniqueness**: Rate of unique predictions
- **Coverage Analysis**: Ball space exploration
- **Entropy Measures**: Prediction randomness

## 📈 Visualization Dashboard

The system generates comprehensive visualizations:

- **Frequency Heatmaps**: Ball occurrence patterns
- **Performance Comparisons**: Model accuracy charts
- **Temporal Analysis**: Time-based pattern detection
- **Distribution Plots**: Statistical distribution analysis
- **Correlation Matrices**: Feature relationship analysis

## 🔧 Configuration

### Environment Variables
```bash
# Optional: Set custom data paths
export LOTTO_DATA_PATH="/path/to/data"
export LOTTO_LOG_PATH="/path/to/logs"
```

### Model Parameters
Edit model configurations in respective files:
- Markov order in `models/markov_model.py`
- ML hyperparameters in `models/ml_model.py`
- Neural network architecture in `models/deep_model.py`

## 📚 Usage Examples

### Basic Prediction
```python
from models.frequency_model import FrequencyModel
import pandas as pd

# Load data
df = pd.read_csv('data/processed/pcso_lotto_cleaned.csv')
df = df[df['GameType'] == '6/42']

# Train and predict
model = FrequencyModel('6/42')
model.fit(df)
prediction = model.predict()
print(f"Prediction: {prediction}")
```

### Model Comparison
```python
from main import LottoPredictionPipeline

pipeline = LottoPredictionPipeline()
results = pipeline.run_full_pipeline(
    game_type='6/42',
    collect_data=False,
    num_predictions=100
)

# View results
for model_name, metrics in results.items():
    print(f"{model_name}: {metrics['average_matches']:.3f} avg matches")
```

### Custom Evaluation
```python
from utils.metrics import LottoMetrics

metrics = LottoMetrics('6/42')
report = metrics.generate_comprehensive_report(
    model_name='MyModel',
    predictions=my_predictions,
    actual_draws=actual_results
)
print(report)
```

## 🧪 Experimental Results

Based on preliminary testing:

- **Baseline Performance**: ~1.0 matches per prediction (theoretical)
- **Best Model**: Typically frequency-based or ensemble
- **Improvement Range**: 0-15% over random baseline
- **Statistical Significance**: Generally not significant
- **Conclusion**: Limited evidence of predictable patterns

> **Note**: Results vary based on data quality, sample size, and game type.

## 🔬 Scientific Validity

### Methodology
- **Controlled Experiments**: Standardized evaluation protocols
- **Statistical Testing**: Rigorous significance testing
- **Reproducibility**: Fixed random seeds and documented procedures
- **Validation**: Out-of-sample testing and cross-validation

### Limitations
- **Sample Size**: Limited historical data availability
- **External Validity**: Results specific to PCSO games
- **Temporal Stability**: Patterns may change over time
- **Randomness Assumption**: Assumes fair drawing mechanisms

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add unit tests for new features
- Update documentation for API changes
- Ensure all models pass evaluation pipeline

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **PCSO** for providing public lottery data
- **scikit-learn** and **TensorFlow** communities
- **Statistical learning** research community
- **Open source** contributors

## ⚠️ Legal Disclaimer

This software is provided for **educational and research purposes only**. The authors:

- Do NOT encourage gambling or lottery participation
- Are NOT responsible for any financial losses
- Do NOT guarantee prediction accuracy
- Recommend treating this as academic research

**Use responsibly and in accordance with local laws.**

## 📞 Support

For questions, issues, or contributions:

- Open an issue on GitHub
- Check the documentation in `/docs`
- Review example notebooks in `/notebooks`
- Consult the API reference in code docstrings

---

**Remember: This is a statistical learning experiment, not a gambling tool!** 🎯📊🧠