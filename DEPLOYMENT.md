# HeartTune - Heart Disease Prediction AI

A Flask-based web application that uses machine learning to predict heart disease risk based on various medical parameters.

## Features

- Heart disease risk prediction using machine learning
- Interactive web interface
- Patient report generation with PDF export
- CSV export for batch analysis
- SQLite database for report storage
- AI-powered health assistant

## Local Development

### Prerequisites

- Python 3.12 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/AkshitKuniyal/HeartTune.git
cd HeartTune
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python app.py
```

4. Open your browser and navigate to `http://localhost:5000`

## Deployment to Vercel

### Quick Deploy

1. Install Vercel CLI (if not already installed):
```bash
npm install -g vercel
```

2. Deploy to Vercel:
```bash
vercel
```

### Configuration Files

The project includes the following Vercel configuration files:

- `vercel.json` - Main Vercel configuration
- `.python-version` - Specifies Python version (3.12)
- `.vercelignore` - Files to exclude from deployment

### Environment Variables

No additional environment variables are required for basic functionality. If using the AI assistant feature, you may need to add your OpenAI API key.

## Project Structure

```
HeartTune/
├── app.py                      # Main Flask application
├── model_utils.py              # Model loading and preprocessing utilities
├── fallback_model.py           # Fallback prediction model
├── train_model.py              # Model training script
├── requirements.txt            # Python dependencies
├── vercel.json                 # Vercel deployment config
├── .python-version             # Python version specification
├── templates/                  # HTML templates
│   ├── homepage.html
│   ├── reports.html
│   ├── KYT.html
│   └── AI_Assist.html
├── static/                     # Static assets (CSS, JS, images)
└── heart_reports.db            # SQLite database (created at runtime)
```

## API Endpoints

- `GET /` - Homepage
- `POST /predict` - Make heart disease prediction
- `GET /reports` - View all reports
- `GET /api/reports` - Get all reports as JSON
- `GET /api/reports/<id>` - Get specific report
- `DELETE /api/reports/<id>` - Delete specific report
- `GET /export/report/<id>/pdf` - Export report as PDF
- `GET /export/reports/csv` - Export all reports as CSV
- `GET /health` - Health check endpoint

## Technologies Used

- **Backend**: Flask (Python)
- **Machine Learning**: scikit-learn, pandas, numpy
- **Database**: SQLite
- **PDF Generation**: ReportLab
- **Deployment**: Vercel (Serverless)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
