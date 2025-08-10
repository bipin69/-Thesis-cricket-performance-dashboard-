# 🏏 Australian Men's Cricket Team Performance Dashboard

An AI-driven analytical dashboard for optimizing the performance of the Australian Men's Cricket Team using data-driven approaches and machine learning predictions.

## 🚀 Features

### Main Dashboard
- **Dynamic Filtering**: Filter by season, venue, and opponent
- **Player Comparison**: Compare performance between two Australian players
- **Team Summary**: Overall team performance metrics
- **Performance Trends**: 5-match moving average analysis
- **AI Predictions**: Machine learning-based run predictions

### Advanced Analytics
- **Player Stats**: Comprehensive batting and bowling statistics
- **Partnership Analysis**: Top 10 batting partnerships
- **Head-to-Head Stats**: Player vs. specific team analysis
- **Interactive Charts**: Dynamic visualizations with player type filtering

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (Random Forest)
- **Visualization**: Plotly Express
- **Data**: ODI Match Data (2018-2023)

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/cricket-performance-dashboard.git
   cd cricket-performance-dashboard
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the dashboard**
   ```bash
   streamlit run app_streamlit.py
   ```

## 📊 Data Structure

The dashboard uses ODI match data filtered for:
- **Team**: Australia only
- **Period**: 2018-2023
- **Format**: Ball-by-ball data

## 🔧 Project Structure

```
cricket-performance-dashboard/
├── app_streamlit.py          # Main Streamlit application
├── data_processing.py        # Data loading and processing functions
├── model.py                  # Machine learning model
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── Data/                     # Data directory
    └── AUS_ODI_Match_Data_2018_2023.csv
```

## 🎯 Key Capabilities

- **Real-time Data Filtering**: Dynamic dropdowns based on available data
- **Smart Player Selection**: Separate batsmen and bowlers lists
- **Intelligent Opponent Filtering**: Only shows relevant opponents for selected players
- **Comprehensive Analytics**: Batting averages, strike rates, economy rates
- **Interactive Visualizations**: Line charts, bar charts, pie charts, heatmaps
- **Data Export**: Download player statistics as CSV

## 🤖 AI Features

- **Performance Prediction**: Machine learning model for run prediction
- **Feature Engineering**: Season, venue, team-based predictions
- **Model Training**: Random Forest Regressor with train-test split

## 📈 Usage Examples

1. **Player Performance Analysis**: Select players and analyze their stats
2. **Team Performance**: View overall team metrics and trends
3. **Opponent Analysis**: Analyze performance against specific teams
4. **Partnership Insights**: Discover top batting partnerships
5. **Predictive Analytics**: Get AI-powered performance predictions

## 🤝 Contributing

This project is part of a thesis on "Player Performance Prediction Using Artificial Intelligence: Data-driven Analytical Approaches to Optimize the Performance of the Australian Men's Cricket Team."

## 📝 License

This project is for academic research purposes.

## 📧 Contact

For questions about this project, please refer to the thesis documentation.

---

**Note**: This dashboard is specifically designed for analyzing Australian Men's Cricket Team performance data from 2018-2023 ODI matches. 