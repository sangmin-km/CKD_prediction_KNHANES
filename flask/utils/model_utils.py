def validate_ckd_input(data):
    required_fields = [
        'Gender', 'Age', 'Household Income (5th Decile)', 'Education Level',
        'Energy', 'Protein', 'Fat', 'Carbohydrate', 'Calcium', 'Phosphorus',
        'Iron', 'Potassium', 'Sodium', 'Niacin', 'Vitamin C', 'Retinol',
        'Beta-Carotene', 'Aerobic Physical Activity', 'Hypertension Status',
        'Obesity Status', 'Diabetes Status', 'Cholesterol', 'Dietary Fiber',
        'Current Smoker', 'Current Drinking'
    ]
    
    missing_fields = []
    
    for field in required_fields:
        if field not in data or data[field] == '' or data[field] is None:
            missing_fields.append(field)
    
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"

    for field in required_fields:
        if field in data:
            try:
                float(data[field])
            except (ValueError, TypeError):
                return False, f"'{field}' must be a valid number"
    
    return True, ""

def format_prediction_result(prediction_data):
    if 'ckd_probability' in prediction_data:
        ckd_prob = float(prediction_data['ckd_probability']) * 100
        risk_level = "High" if ckd_prob > 70 else "Medium" if ckd_prob > 30 else "Low"
        
        return {
            'ckd_probability_percent': round(ckd_prob, 1),
            'risk_level': risk_level,
            'interpretation': get_risk_interpretation(ckd_prob)
        }
    
    return prediction_data

def get_risk_interpretation(probability):
    if probability >= 80:
        return "High risk - Immediate medical attention recommended"
    elif probability >= 60:
        return "Moderate to high risk - Consult with nephrologist"
    elif probability >= 40:
        return "Moderate risk - Regular monitoring advised"
    elif probability >= 20:
        return "Low to moderate risk - Routine checkups recommended"
    else:
        return "Low risk - Continue healthy lifestyle"

def get_field_descriptions():
    return {
        'Gender': {'desc': 'Gender (1=Male, 0=Female)', 'unit': '', 'range': '0-1'},
        'Age': {'desc': 'Age', 'unit': 'years', 'range': '18-100'},
        'Household Income (5th Decile)': {'desc': 'Income Level', 'unit': 'decile', 'range': '1-10'},
        'Education Level': {'desc': 'Education Level', 'unit': 'level', 'range': '1-5'},
        'Energy': {'desc': 'Daily Energy Intake', 'unit': 'kcal', 'range': '1000-3000'},
        'Protein': {'desc': 'Daily Protein Intake', 'unit': 'g', 'range': '20-100'},
        'Fat': {'desc': 'Daily Fat Intake', 'unit': 'g', 'range': '10-150'},
        'Carbohydrate': {'desc': 'Daily Carbohydrate Intake', 'unit': 'g', 'range': '100-800'},
        'Calcium': {'desc': 'Daily Calcium Intake', 'unit': 'mg', 'range': '200-2000'},
        'Phosphorus': {'desc': 'Daily Phosphorus Intake', 'unit': 'mg', 'range': '500-3000'},
        'Iron': {'desc': 'Daily Iron Intake', 'unit': 'mg', 'range': '1-20'},
        'Potassium': {'desc': 'Daily Potassium Intake', 'unit': 'mg', 'range': '1000-15000'},
        'Sodium': {'desc': 'Daily Sodium Intake', 'unit': 'mg', 'range': '1000-10000'},
        'Niacin': {'desc': 'Daily Niacin Intake', 'unit': 'mg', 'range': '5-50'},
        'Vitamin C': {'desc': 'Daily Vitamin C Intake', 'unit': 'mg', 'range': '10-500'},
        'Retinol': {'desc': 'Daily Retinol Intake', 'unit': 'ug', 'range': '50-1000'},
        'Beta-Carotene': {'desc': 'Daily Beta-Carotene Intake', 'unit': 'ug', 'range': '1000-20000'},
        'Aerobic Physical Activity': {'desc': 'Aerobic Exercise', 'unit': '1=Yes, 0=No', 'range': '0-1'},
        'Hypertension Status': {'desc': 'High Blood Pressure', 'unit': '1=Yes, 0=No', 'range': '0-1'},
        'Obesity Status': {'desc': 'Obesity', 'unit': '1=Yes, 0=No', 'range': '0-1'},
        'Diabetes Status': {'desc': 'Diabetes', 'unit': '1=Yes, 0=No', 'range': '0-1'},
        'Cholesterol': {'desc': 'Blood Cholesterol', 'unit': 'mg/dL', 'range': '100-300'},
        'Dietary Fiber': {'desc': 'Daily Fiber Intake', 'unit': 'g', 'range': '10-50'},
        'Current Smoker': {'desc': 'Currently Smoking', 'unit': '1=Yes, 0=No', 'range': '0-1'},
        'Current Drinking': {'desc': 'Currently Drinking Alcohol', 'unit': '1=Yes, 0=No', 'range': '0-1'}
    }