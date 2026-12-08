import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title= 'BulkOrCut Meal',
    page_icon= '🥗',
    layout= 'centered'
)

st.title('Bulk or Cut? AI Meal Analyzer 🥗')
st.write('Input your meal macros and let the machine learning model classify your meal goal.')

# Load the Model
@st.cache_resource
def load_pipeline():
    return joblib.load("best_meal_model.joblib")

pipeline = load_pipeline()

def NumberInput(name, min, max, step):
    number_input = st.number_input(
        name, 
        min_value=min,  # Minimum Carat Value In Dataset
        max_value=max, # Maximum Carat Value In Dataset
        step=step,
        value= None
    )
    return number_input

serving = NumberInput('Meal Weight (Serving) in grams', 94, 698, 1)

col1,col2 = st.columns(2)

with col1:
    calories = NumberInput('Calories (kcal)', 148, 1128, 1)
    carbs = NumberInput('Carbohydrates (gram)', 2.5, 130.7, 1.0)

with col2:
    protein = NumberInput('Protein (gram)', 8.9, 79.9, 1.0)
    fat = NumberInput('Fat (gram)', 1.3, 47.5, 1.0)


values = [serving, calories, carbs, protein, fat]

btn = st.button('Predict Meal Goal 🥗')

if btn:
    if any(v is None for v in values):
        st.info('Incomplete Data, Please Complete The Data')
    else:

        cal_density_100g = (calories / serving) * 100
        protein_cal_share = (protein * 4 ) / calories
        carbs_cal_share = (carbs * 4) / calories
        fat_cal_share = (fat * 9) / calories

        user_inputs = {
            'serving_g': [serving],
            'calories' : [calories],
            'protein_g' : [protein],
            'carbs_g' : [carbs],
            'fat_g' : [fat],
            'cal_density_100g' : [cal_density_100g],
            'prot_cal_share' : [protein_cal_share],
            'carbs_cal_share' : [carbs_cal_share],
            'fat_cal_share' : [fat_cal_share]
        }

        label_map = {0: "Cutting", 1: "Bulking"}
        user_inputs_df = pd.DataFrame(user_inputs)
        predict = pipeline.predict(user_inputs_df)[0]
        result = label_map[predict]

        if result == 'Cutting':
            st.success('🔥 **Cutting Meal**')
        else:
            st.success('💪 **Bulking Meal**')

    

