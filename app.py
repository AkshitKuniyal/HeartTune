from flask import Flask, render_template, request, jsonify, send_file
from sklearn.preprocessing import StandardScaler
import os
import logging
from datetime import datetime

import json
import sqlite3
from datetime import datetime
from io import StringIO, BytesIO
import csv
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
# Add this import if not present
from fallback_model import FallbackModel
# Import model utilities
from model_utils import load_model_artifacts, preprocess_input, prepare_features

# Choose writable database location for Vercel Serverless environment
IS_VERCEL = os.environ.get('VERCEL') == '1' or 'AWS_LAMBDA_FUNCTION_NAME' in os.environ
DB_PATH = '/tmp/heart_reports.db' if IS_VERCEL else 'heart_reports.db'

app = Flask(__name__)

# Global variables for model artifacts
model = None
scaler = None
feature_names = None
model_status = "Not loaded"    

@app.route('/')
def homepage():
    """Serve the main HTML page"""
    initialize_model()
    return render_template('homepage.html')
@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        print("🎯 Predict endpoint called")
        
        if model is None:
            initialize_model()
        
        data = request.get_json()
        print(f"📊 Received raw data: {data}")
        
        if not data:
            return jsonify({'status': 'error', 'error': 'No data received'}), 400
        
        # Preprocess and validate input
        input_data = preprocess_input(data)
        print(f"✅ Preprocessed data: {input_data}")
        
        # Prepare features
        df_input = prepare_features(input_data, feature_names)
        print(f"📋 DataFrame shape: {df_input.shape}")
        
        # Make prediction with ML model
        if model is not None and model_status == "Real model loaded":
            print("🤖 Making ML prediction...")
            ml_probability = model.predict_proba(df_input)[0][1]
            
            # Apply clinical rules correction
            from model_utils import apply_clinical_rules_correction
            probability = apply_clinical_rules_correction(ml_probability, input_data)
        else:
            # Fallback to clinical rules only
            from model_utils import apply_clinical_rules_correction
            probability = apply_clinical_rules_correction(0.5, input_data)  # Start with 50%
        
        probability_percent = round(probability * 100, 2)
        prediction = int(probability > 0.5)
        
        print(f"🔮 Final prediction: {prediction}")
        print(f"📈 Probability: {probability_percent}%")
        print(f"🤖 Model type: {model_status}")
        
        # Store the report
        report_id = store_report(data, probability_percent, prediction, model_status)
        
        return jsonify({
            'status': 'success',
            'probability': probability_percent,
            'prediction': prediction,
            'model_type': model_status,
            'report_id': report_id
        })
        
    except Exception as e:
        print(f"💥 Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'error': str(e),
            'model_type': model_status
        }), 500
@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_type': model_status
    })

def initialize_model():
    """Initialize model artifacts"""
    global model, scaler, feature_names, model_status
    
    # Try to load real model
    model, scaler, feature_names, message = load_model_artifacts()
    
    if model is not None:
        model_status = "Real model loaded"
        print(f"✓ {message}")
    else:
        # Fallback to simple model
        print("⚠ Using fallback model")
        from fallback_model import FallbackModel
        model = FallbackModel()
        scaler = StandardScaler()
        feature_names = ['Age', 'Sex', 'Chest_pain_type', 'BP', 'Cholesterol', 
                        'FBS_over_120', 'EKG_results', 'Max_HR', 'Exercise_angina', 
                        'ST_depression', 'Slope_of_ST', 'Number_of_vessels_fluro', 'Thallium']
        model_status = "Fallback model loaded"
    
    return model is not None

def init_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                patient_data TEXT NOT NULL,
                probability REAL NOT NULL,
                prediction INTEGER NOT NULL,
                model_type TEXT NOT NULL
            )
        ''')
        conn.commit()
        print("✓ Database initialized successfully")
    except Exception as e:
        print(f"✗ Database initialization error: {e}")
    finally:
        if conn:
            conn.close()

def check_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='reports'")
        table_exists = c.fetchone() is not None
        conn.close()
        return table_exists
    except:
        return False

def store_report(patient_data, probability, prediction, model_type):
    """Store report in database with enhanced error handling"""
    try:
        print(f"📝 Attempting to store report: prediction={prediction}, probability={probability}")
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Verify table exists
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='reports'")
        if not c.fetchone():
            print("❌ Reports table doesn't exist!")
            init_db()
        
        # Insert the report
        timestamp = datetime.now().isoformat()
        patient_data_json = json.dumps(patient_data)
        
        c.execute('''
            INSERT INTO reports (timestamp, patient_data, probability, prediction, model_type)
            VALUES (?, ?, ?, ?, ?)
        ''', (timestamp, patient_data_json, probability, prediction, model_type))
        
        conn.commit()
        report_id = c.lastrowid
        conn.close()
        
        print(f"✅ Report stored successfully! ID: {report_id}")
        return report_id
        
    except Exception as e:
        print(f"❌ Error storing report: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return None
    finally:
        if 'conn' in locals():
            conn.close()

def get_all_reports():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT * FROM reports ORDER BY timestamp DESC')
    reports = c.fetchall()
    conn.close()
    
    formatted_reports = []
    for report in reports:
        formatted_reports.append({
            'id': report[0],
            'timestamp': report[1],
            'patient_data': json.loads(report[2]),
            'probability': report[3],
            'prediction': report[4],
            'model_type': report[5]
        })
    return formatted_reports

def get_report_by_id(report_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT * FROM reports WHERE id = ?', (report_id,))
    report = c.fetchone()
    conn.close()
    
    if report:
        return {
            'id': report[0],
            'timestamp': report[1],
            'patient_data': json.loads(report[2]),
            'probability': report[3],
            'prediction': report[4],
            'model_type': report[5]
        }
    return None

@app.route('/KYT')
def KYT():
    """Serve the Know Your Tests page"""
    initialize_model()
    return render_template('KYT.html')

@app.route('/reports')
def reports():
    """Serve the Reports page"""
    initialize_model()
    all_reports = get_all_reports()
    return render_template('reports.html', reports=all_reports)

@app.route('/api/reports')
def api_reports():
    """API endpoint to get all reports"""
    all_reports = get_all_reports()
    return jsonify(all_reports)

@app.route('/api/reports/<int:report_id>')
def api_report_detail(report_id):
    """API endpoint to get specific report"""
    report = get_report_by_id(report_id)
    if report:
        return jsonify(report)
    else:
        return jsonify({'error': 'Report not found'}), 404

@app.route('/export/report/<int:report_id>/pdf')
def export_report_pdf(report_id):
    """Export specific report as PDF"""
    report = get_report_by_id(report_id)
    if not report:
        return "Report not found", 404
    
    # Create PDF
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
        textColor=colors.HexColor('#0a1931')
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=12,
        spaceAfter=12,
        textColor=colors.HexColor('#0a1931')
    )
    
    normal_style = styles['Normal']
    
    # Build PDF content
    story = []
    
    # Title
    story.append(Paragraph("HeartTune AI - Medical Report", title_style))
    story.append(Spacer(1, 12))
    
    # Report metadata
    story.append(Paragraph(f"Report ID: HT-{report['id']:04d}", heading_style))
    story.append(Paragraph(f"Generated on: {format_datetime(report['timestamp'])}", normal_style))
    story.append(Paragraph(f"Analysis Model: {report['model_type']}", normal_style))
    story.append(Spacer(1, 20))
    
    # Risk Assessment
    risk_status = "HIGH RISK" if report['prediction'] == 1 else "LOW RISK"
    risk_color = colors.red if report['prediction'] == 1 else colors.green
    
    risk_style = ParagraphStyle(
        'RiskStyle',
        parent=styles['Normal'],
        fontSize=14,
        textColor=risk_color,
        spaceAfter=12
    )
    
    story.append(Paragraph("RISK ASSESSMENT", heading_style))
    story.append(Paragraph(f"Status: {risk_status}", risk_style))
    story.append(Paragraph(f"Probability: {report['probability']}%", normal_style))
    story.append(Spacer(1, 20))
    
    # Patient Data
    story.append(Paragraph("PATIENT DATA", heading_style))
    
    patient_data = report['patient_data']
    data_table_data = [['Parameter', 'Value']]
    
    # Map field names to readable labels
    field_labels = {
        'Age': 'Age',
        'Sex': 'Gender',
        'Chest_pain_type': 'Chest Pain Type',
        'BP': 'Blood Pressure',
        'Cholesterol': 'Cholesterol',
        'FBS_over_120': 'Fasting Blood Sugar > 120',
        'EKG_results': 'EKG Results',
        'Max_HR': 'Maximum Heart Rate',
        'Exercise_angina': 'Exercise Induced Angina',
        'ST_depression': 'ST Depression',
        'Slope_of_ST': 'Slope of ST Segment',
        'Number_of_vessels_fluro': 'Vessels Colored',
        'Thallium': 'Thallium Test'
    }
    
    for key, value in patient_data.items():
        label = field_labels.get(key, key)
        data_table_data.append([label, str(value)])
    
    data_table = Table(data_table_data, colWidths=[200, 200])
    data_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#d4af37')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(data_table)
    story.append(Spacer(1, 20))
    
    # Recommendations
    story.append(Paragraph("RECOMMENDATIONS", heading_style))
    recommendations = []
    
    # 1. Primary Recommendation based on Risk
    if report['prediction'] == 1:
        recommendations.append("Immediate Cardiologist Consultation: Schedule a diagnostic review with a cardiologist for a comprehensive cardiac evaluation.")
    else:
        recommendations.append("Routine Cardiovascular Screening: Maintain your healthy baseline and coordinate standard annual physical checkups.")
        
    # 2. Blood Pressure
    bp = int(patient_data.get('BP', 120))
    if bp > 140:
        recommendations.append("Blood Pressure: Stage 2 Hypertension observed. Consult your physician regarding pharmacotherapy and limit sodium to <1,500 mg daily.")
    elif bp > 120:
        recommendations.append("Blood Pressure: Elevated BP observed. Target sodium reduction and increase potassium-rich dietary options.")
        
    # 3. Cholesterol
    chol = int(patient_data.get('Cholesterol', 200))
    if chol > 240:
        recommendations.append("Lipid Panel: High cholesterol observed. A lipid-lowering therapy evaluation is advised; minimize saturated fats.")
    elif chol > 200:
        recommendations.append("Lipid Panel: Borderline cholesterol. Focus on oatmeal, legumes, and soluble fibers to naturally lower lipids.")
        
    # 4. Blood Sugar
    fbs = int(patient_data.get('FBS_over_120', 0))
    if fbs == 1:
        recommendations.append("Glycemic Index: Fasting blood sugar is elevated. Discuss pre-diabetes screening (HbA1c) with your primary physician.")
        
    # 5. Exercise / Exertional Ischemia
    exang = int(patient_data.get('Exercise_angina', 0))
    thal = int(patient_data.get('Thallium', 3))
    oldpeak = float(patient_data.get('ST_depression', 0.0))
    
    if exang == 1 or thal == 7 or oldpeak > 1.5:
        recommendations.append("Physical Exercise: Warning: Indicators of exertional ischemia present. Avoid strenuous self-guided exercise until cleared by stress testing.")
    else:
        age_val = int(patient_data.get('Age', 50))
        target_min = round((220 - age_val) * 0.6)
        target_max = round((220 - age_val) * 0.75)
        recommendations.append(f"Physical Exercise: Maintain 150 mins of moderate aerobic training weekly. Target heart rate: {target_min}-{target_max} bpm.")
        
    # 6. LVH (Left Ventricular Hypertrophy)
    restecg = int(patient_data.get('EKG_results', 0))
    if restecg == 2:
        recommendations.append("EKG Findings: LVH observed. Chronic high BP must be aggressively managed to prevent or reverse heart chamber thickening.")
        
    # 7. Stress
    recommendations.append("Stress Management: Incorporate mindfulness, deep breathing, or yoga to lower baseline arterial tension.")
    
    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", normal_style))
    
    story.append(Spacer(1, 20))
    
    # Disclaimer
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.grey,
        spaceBefore=20
    )
    
    story.append(Paragraph("Medical Disclaimer: This report is for educational purposes only and should not replace professional medical advice. Always consult with qualified healthcare providers for medical decisions.", disclaimer_style))
    
    # Build PDF
    doc.build(story)
    
    buffer.seek(0)
    filename = f"HeartTune_Report_{report['id']}_{datetime.now().strftime('%Y%m%d')}.pdf"
    
    return send_file(buffer, as_attachment=True, download_name=filename, mimetype='application/pdf')

@app.route('/export/reports/csv')
def export_reports_csv():
    """Export all reports as CSV"""
    reports = get_all_reports()
    
    output = StringIO()
    writer = csv.writer(output)
    
    # Write header
    writer.writerow(['Report ID', 'Date', 'Time', 'Risk Probability', 'Risk Status', 'Model Used'])
    
    # Write data
    for report in reports:
        dt = format_datetime(report['timestamp'])
        date_part = dt.split(' ')[0]
        time_part = dt.split(' ')[1] if ' ' in dt else ''
        risk_status = "High Risk" if report['prediction'] == 1 else "Low Risk"
        
        writer.writerow([
            f"HT-{report['id']:04d}",
            date_part,
            time_part,
            f"{report['probability']}%",
            risk_status,
            report['model_type']
        ])
    
    output.seek(0)
    filename = f"HeartTune_Reports_Export_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    
    return send_file(
        BytesIO(output.getvalue().encode('utf-8')),
        as_attachment=True,
        download_name=filename,
        mimetype='text/csv'
    )

def format_datetime(iso_string):
    """Format ISO datetime string to readable format"""
    try:
        dt = datetime.fromisoformat(iso_string)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return iso_string

@app.route('/AI_Assist')
def AI():
    """Serve the main HTML page"""
    initialize_model()
    return render_template('AI_Assist.html')

@app.route('/api/reports/<int:report_id>', methods=['DELETE'])
def delete_report(report_id):
    """Delete a specific report"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Check if report exists
        c.execute('SELECT id FROM reports WHERE id = ?', (report_id,))
        if not c.fetchone():
            return jsonify({'status': 'error', 'message': 'Report not found'}), 404
        
        # Delete the report
        c.execute('DELETE FROM reports WHERE id = ?', (report_id,))
        conn.commit()
        conn.close()
        
        return jsonify({
            'status': 'success', 
            'message': f'Report #{report_id} deleted successfully'
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error deleting report: {str(e)}'
        }), 500
    
@app.route('/debug/db')
def debug_db():
    """Debug endpoint to check database status"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        # Check table structure
        c.execute("PRAGMA table_info(reports)")
        table_info = c.fetchall()
        
        # Count reports
        c.execute("SELECT COUNT(*) FROM reports")
        count = c.fetchone()[0]
        
        # Get latest reports
        c.execute("SELECT id, timestamp, prediction FROM reports ORDER BY id DESC LIMIT 5")
        latest_reports = c.fetchall()
        
        conn.close()
        
        return jsonify({
            'table_structure': table_info,
            'total_reports': count,
            'latest_reports': latest_reports,
            'db_file_exists': os.path.exists(DB_PATH)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Initialize database and model at module level for Vercel
init_db()

# Verify database was created
if not check_db():
    print("❌ Database setup failed! Creating fresh database...")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    init_db()

# Initialize model
initialize_model()

if __name__ == '__main__':
    print(f"🚀 Flask app starting with: {model_status}")
    app.run(debug=True, host='0.0.0.0', port=5000)

# For Vercel serverless deployment
app = app