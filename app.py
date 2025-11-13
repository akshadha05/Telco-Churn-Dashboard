import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st # The core library for the web app

# --- Configuration and Setup ---

# Set wide layout for the dashboard
st.set_page_config(layout="wide", page_title="Telco Churn Analytics Workbench")

# Set Seaborn style for better aesthetics
sns.set_theme(style="whitegrid", palette="flare")

# --- 1. Data Simulation and Initialization ---

@st.cache_data
def create_simulated_data():
    """Generates the in-memory DataFrames needed for analysis and visualization."""
    np.random.seed(42)
    N = 500
    
    # Customer Insights Data
    data = {
        'customerID': [1000 + i for i in range(N)],
        'tenure': np.random.randint(1, 73, N),
        'MonthlyCharges': np.random.uniform(20, 120, N),
        'TotalCharges': np.random.uniform(100, 5000, N),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], N, p=[0.55, 0.25, 0.20]),
        'InternetService': np.random.choice(['Fiber optic', 'DSL', 'No'], N, p=[0.45, 0.30, 0.25]),
        'TechSupport': np.random.choice([True, False], N, p=[0.3, 0.7]),
        'Gender': np.random.choice(['Male', 'Female'], N),
        'Month': np.random.choice(range(1, 13), N),
    }
    df = pd.DataFrame(data)

    # Base Churn Probability Score
    df['ChurnProbability'] = (
        0.5 + 
        0.3 * (df['MonthlyCharges'] / df['MonthlyCharges'].max()) -
        0.2 * (df['tenure'] / df['tenure'].max()) -
        0.1 * (df['TechSupport'].astype(int))
    ).clip(0.01, 0.99)
    
    # Store the initial (pre-simulation) ChurnProbability for reset/comparison
    df['BaseChurnProbability'] = df['ChurnProbability']
    
    # Static list of offer names for structured calculation
    df['Offer_20PctDiscount_1Yr'] = df.apply(lambda x: x['TotalCharges'] * 0.15 if x['Contract'] == 'Month-to-month' else 0, axis=1)
    df['Offer_FreeStreaming'] = df.apply(lambda x: x['TotalCharges'] * 0.05 if x['InternetService'] == 'Fiber optic' else 0, axis=1)
    df['Offer_FreeSecurity'] = df.apply(lambda x: x['TotalCharges'] * 0.03 if x['TechSupport'] == False else 0, axis=1)

    # Churn Drivers Data (Static for visualization)
    df_drivers = pd.DataFrame([
        {'Feature': 'Contract', 'ImportanceScore': 0.85},
        {'Feature': 'MonthlyCharges', 'ImportanceScore': 0.72},
        {'Feature': 'InternetService', 'ImportanceScore': 0.61},
        {'Feature': 'TechSupport', 'ImportanceScore': 0.55},
        {'Feature': 'Gender', 'ImportanceScore': 0.40},
    ])
    
    return df, df_drivers

# Initialize the Master DataFrames (using st.session_state for mutable data)
if 'df_insights' not in st.session_state:
    st.session_state.df_insights, st.session_state.df_drivers = create_simulated_data()
if 'df_filtered' not in st.session_state:
    st.session_state.df_filtered = st.session_state.df_insights.copy()

df_insights = st.session_state.df_insights
df_drivers = st.session_state.df_drivers
    
# --- 2. Chatbot Analytical Functions ---

def get_overall_churn_rate(df):
    churn_rate = df['ChurnProbability'].mean() * 100
    return f"The overall churn rate for the selected segment is **{churn_rate:.2f}%**."

def get_total_expected_loss(df):
    total_loss = df['ExpectedRevenueLoss'].sum()
    total_loss_formatted = f"${total_loss:,.2f}"
    return f"The **total potential revenue loss** across the selected customer segment is **{total_loss_formatted}**."

def get_net_expected_savings(df):
    net_savings = df['NetExpectedSavings'].sum()
    formatted_savings = f"${net_savings:,.2f}"
    
    if net_savings >= 0:
        return f"By implementing the **Optimal Offer** strategy at the simulated costs, the projected **Net Expected Savings (ROI)** is a positive **{formatted_savings}**."
    else:
        return f"The projected **Net Expected Savings (ROI)** is a negative **{formatted_savings}**. This suggests the optimal offer strategy is still too expensive relative to the potential loss avoided."

def get_risk_customers(df):
    if df.empty:
        return "No customers found in the current filter selection."
    top_customers = df.sort_values(by='ExpectedRevenueLoss', ascending=False).head(3)
    
    output = "The top 3 customers by Expected Revenue Loss in this segment:\n\n"
    output += top_customers[['customerID', 'RiskSegment', 'ChurnProbability', 'ExpectedRevenueLoss', 'OptimalOffer']].to_markdown(
        index=False, 
        floatfmt=(".0f", "", ".4f", ",.2f", "")
    )
    return output

def get_churn_drivers(df_drivers):
    output = "The top 5 business drivers of customer churn (by importance) are:\n\n"
    output += df_drivers.to_markdown(
        index=False, 
        floatfmt=(".4f")
    )
    return output

# --- 3. Core Logic: Filtering and Simulation ---

def apply_filters(df_input=None, filters=None, simulation_params=None):
    """
    Applies filters, custom thresholds, and offer costs to the master DataFrame.
    Used for both main dashboard update and driver impact simulation.
    """
    
    # Use the base data or the passed input DF
    current_df = df_input.copy() if df_input is not None else df_insights.copy()
    
    # Get parameters from the Streamlit UI state (or from simulation_params dict)
    is_main_update = df_input is None
    
    if is_main_update:
        # Standard Filters (from the main UI sidebar)
        current_df = current_df[current_df['Contract'].isin(st.session_state.contract_filter)]
        current_df = current_df[current_df['InternetService'].isin(st.session_state.service_filter)]
        min_t, max_t = st.session_state.tenure_filter
        current_df = current_df[(current_df['tenure'] >= min_t) & (current_df['tenure'] <= max_t)]

        # Simulation parameters from UI
        med_thresh = st.session_state.medium_risk
        high_thresh = st.session_state.high_risk
        cost_1 = st.session_state.cost_20_pct
        cost_2 = st.session_state.cost_streaming
        cost_3 = st.session_state.cost_security
        min_roi = st.session_state.min_roi
        comp_multiplier = st.session_state.competitor_multiplier
    else:
        # Parameters passed from the Impact Simulation handler
        med_thresh = simulation_params['medium_risk']
        high_thresh = simulation_params['high_risk']
        cost_1 = simulation_params['cost_20_pct']
        cost_2 = simulation_params['cost_streaming']
        cost_3 = simulation_params['cost_security']
        min_roi = simulation_params['min_roi']
        comp_multiplier = simulation_params['competitor_multiplier']


    # Reset Churn Probability to the base score
    current_df['ChurnProbability'] = current_df['BaseChurnProbability']
    
    # --- Competitive Pressure ---
    if comp_multiplier > 0:
        # Target customers who are 'Fiber optic' AND 'Month-to-month'
        target_condition = (current_df['InternetService'] == 'Fiber optic') & (current_df['Contract'] == 'Month-to-month')
        current_df.loc[target_condition, 'ChurnProbability'] = current_df['ChurnProbability'] * (1 + comp_multiplier)
        current_df['ChurnProbability'] = current_df['ChurnProbability'].clip(0.01, 0.99)
        
    # --- Custom Risk Segmentation ---
    # Basic validation for thresholds
    if med_thresh >= high_thresh or med_thresh <= 0.01 or high_thresh >= 0.99:
        med_thresh = 0.35
        high_thresh = 0.65
        
    bins = [0, med_thresh, high_thresh, 1.0]
    labels = ['Low Risk', 'Medium Risk', 'High Risk']
    
    current_df['RiskSegment'] = pd.cut(
        current_df['ChurnProbability'],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True
    ).astype(str)
    
    # Recalculate Expected Revenue Loss
    current_df['ExpectedRevenueLoss'] = current_df['ChurnProbability'] * current_df['TotalCharges'] 

    # --- Retention ROI Simulation & Optimal Offer ---
    
    OFFER_SUCCESS_RATE = 0.5 
    
    # Offer 1: 20PctDiscount
    current_df['NetSavings_Offer_1'] = (current_df['ExpectedRevenueLoss'] * OFFER_SUCCESS_RATE) - cost_1
    current_df.loc[current_df['Offer_20PctDiscount_1Yr'] == 0, 'NetSavings_Offer_1'] = -np.inf

    # Offer 2: FreeStreaming
    current_df['NetSavings_Offer_2'] = (current_df['ExpectedRevenueLoss'] * OFFER_SUCCESS_RATE) - cost_2
    current_df.loc[current_df['Offer_FreeStreaming'] == 0, 'NetSavings_Offer_2'] = -np.inf
    
    # Offer 3: FreeSecurity
    current_df['NetSavings_Offer_3'] = (current_df['ExpectedRevenueLoss'] * OFFER_SUCCESS_RATE) - cost_3
    current_df.loc[current_df['Offer_FreeSecurity'] == 0, 'NetSavings_Offer_3'] = -np.inf

    # Calculate the maximum ROI across all available offers
    current_df['MaxNetSavings'] = current_df[['NetSavings_Offer_1', 'NetSavings_Offer_2', 'NetSavings_Offer_3']].max(axis=1)

    # Determine the Optimal Offer (must exceed Minimum ROI)
    def assign_optimal_offer(row):
        max_savings = row['MaxNetSavings']
        
        if max_savings < min_roi:
            return 'No Offer - Failed ROI'
            
        elif row['NetSavings_Offer_1'] == max_savings:
            return 'Offer_20PctDiscount_1Yr'
        elif row['NetSavings_Offer_2'] == max_savings:
            return 'Offer_FreeStreaming'
        elif row['NetSavings_Offer_3'] == max_savings:
            return 'Offer_FreeSecurity'
        else:
            return 'No Offer - Max ROI is Negative'
            
    current_df['OptimalOffer'] = current_df.apply(assign_optimal_offer, axis=1)

    # Final Net Expected Savings column based on the assigned optimal offer
    current_df['NetExpectedSavings'] = np.where(
        current_df['OptimalOffer'] == 'Offer_20PctDiscount_1Yr', current_df['NetSavings_Offer_1'],
        np.where(
            current_df['OptimalOffer'] == 'Offer_FreeStreaming', current_df['NetSavings_Offer_2'],
            np.where(
                current_df['OptimalOffer'] == 'Offer_FreeSecurity', current_df['NetSavings_Offer_3'],
                0.0 # Zero net savings if no offer is sent or ROI fails
            )
        )
    )

    # If this is the main dashboard update, save to session state
    if is_main_update:
        st.session_state.df_filtered = current_df
    
    return current_df

# --- 4. KPI Functions ---

def render_kpis(df, is_simulated=False):
    """Renders the 4 KPI metrics using st.metric."""
    
    if df.empty:
        churn_rate = 0.00
        total_loss = 0
        high_risk_count = 0
        net_savings = 0
    else:
        churn_rate = df['ChurnProbability'].mean() * 100
        total_loss = df['ExpectedRevenueLoss'].sum()
        high_risk_count = df[df['RiskSegment'] == 'High Risk'].shape[0]
        net_savings = df['NetExpectedSavings'].sum()

    context = "Simulated" if is_simulated else "Current"
    
    # Define colors based on risk/gain
    color_churn = "#059669" # Green
    color_loss = "#dc2626"  # Red
    color_savings = "#10b981" # Green
    color_risk = "#f59e0b" # Amber
    
    if is_simulated:
        color_churn = color_loss = color_savings = color_risk = "#9333ea" # Purple for simulation

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label=f'{context} Churn Rate', 
            value=f"{churn_rate:.2f}%", 
            delta_color="off"
        )
        st.markdown(f'<style>div[data-testid="stMetricValue"] {{color: {color_churn};}}</style>', unsafe_allow_html=True)

    with col2:
        st.metric(
            label=f'{context} Potential Loss', 
            value=f"${total_loss:,.0f}", 
            delta_color="off"
        )
        st.markdown(f'<style>div[data-testid="stMetricValue"] {{color: {color_loss};}}</style>', unsafe_allow_html=True)

    with col3:
        st.metric(
            label=f'{context} Net Expected Savings (ROI)', 
            value=f"${net_savings:,.0f}", 
            delta_color="off"
        )
        st.markdown(f'<style>div[data-testid="stMetricValue"] {{color: {color_savings};}}</style>', unsafe_allow_html=True)

    with col4:
        st.metric(
            label=f'{context} High Risk Customers', 
            value=f"{high_risk_count:,}", 
            delta_color="off"
        )
        st.markdown(f'<style>div[data-testid="stMetricValue"] {{color: {color_risk};}}</style>', unsafe_allow_html=True)

# --- 5. Visualization Function ---

def render_visualization(df, driver):
    """Generates and displays the appropriate Seaborn graph."""
    
    if df.empty:
        st.warning("No data to display for the current filter selection.")
        return

    fig, ax = plt.subplots(figsize=(9, 4))
    
    # --- Feature 2: Time-Based Trend Chart ---
    if driver == 'Time-Based Churn Trend':
        trend_data = df.groupby('Month')['ChurnProbability'].mean().reset_index()
        trend_data.rename(columns={'ChurnProbability': 'Average Churn Rate'}, inplace=True)
        trend_data['Average Churn Rate'] *= 100 
        
        sns.lineplot(
            data=trend_data, 
            x='Month', 
            y='Average Churn Rate', 
            marker='o',
            color='#1d4ed8',
            ax=ax
        )
        ax.set_title('Average Churn Rate Trend Over Simulated Months', fontsize=14)
        ax.set_xlabel('Month', fontsize=12)
        ax.set_ylabel('Average Churn Rate (%)', fontsize=12)
        ax.set_xticks(trend_data['Month'].unique())
        
        # Highlight max/min points
        max_month = trend_data.loc[trend_data['Average Churn Rate'].idxmax()]
        min_month = trend_data.loc[trend_data['Average Churn Rate'].idxmin()]

        ax.scatter(max_month['Month'], max_month['Average Churn Rate'], color='#dc2626', zorder=5, s=100)
        ax.scatter(min_month['Month'], min_month['Average Churn Rate'], color='#059669', zorder=5, s=100)
        
    # --- Scatter Plot for Tenure vs Charges ---
    elif driver == 'MonthlyCharges vs Tenure':
        sns.scatterplot(
            data=df, 
            x='tenure', 
            y='MonthlyCharges', 
            hue='ChurnProbability', 
            size=df['ExpectedRevenueLoss'] / 10,
            sizes=(50, 400),
            palette='Reds_r', 
            alpha=0.7,
            legend=False,
            ax=ax
        )
        ax.set_title('Customer Risk: Monthly Charges vs. Tenure (Size by Expected Loss)', fontsize=14)
        ax.set_xlabel('Tenure (Months)', fontsize=12)
        ax.set_ylabel('Monthly Charges ($)', fontsize=12)
        
        # Manually create color bar for Churn Probability
        norm = plt.Normalize(df_insights['ChurnProbability'].min(), df_insights['ChurnProbability'].max())
        sm = plt.cm.ScalarMappable(cmap="Reds_r", norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label('Churn Probability')
        
    # --- Bar Plots for Categorical Drivers ---
    else:
        grouped_data = df.groupby(driver)['ChurnProbability'].mean().reset_index()
        grouped_data.rename(columns={'ChurnProbability': 'Average Churn Rate'}, inplace=True)
        grouped_data['Average Churn Rate'] *= 100 

        ax = sns.barplot(
            data=grouped_data, 
            x=driver, 
            y='Average Churn Rate', 
            hue='Average Churn Rate',
            palette='Reds_r',
            dodge=False,
            legend=False,
            ax=ax
        )
        
        ax.set_title(f'Average Churn Rate by {driver}', fontsize=14)
        ax.set_xlabel(driver, fontsize=12)
        ax.set_ylabel('Average Churn Rate (%)', fontsize=12)
        
        # Annotate bars
        for p in ax.patches:
            ax.annotate(f'{p.get_height():.1f}%', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', 
                        xytext=(0, 9), 
                        textcoords='offset points',
                        fontsize=10)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# --- 6. Chatbot Functions (Adapted for Streamlit) ---

def handle_chat_query():
    query = st.session_state.chat_input.strip()
    if not query:
        return

    df = st.session_state.df_filtered
    
    # Store history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    st.session_state.chat_history.append(f"**You:** {query}")
    
    # Generate response
    response = generate_chatbot_response(query)
    st.session_state.chat_history.append(f"**Your Churn Friend:** {response}")
    
    # Clear the input box after submission
    st.session_state.chat_input = "" 

def generate_chatbot_response(query):
    df = st.session_state.df_filtered
    if df.empty:
        return "The current filter selection yields an empty dataset. Please adjust your filters before asking analytical questions."
        
    query = query.lower()
    if "churn rate" in query:
        return get_overall_churn_rate(df)
    elif "risk customers" in query or "high-risk" in query or "top customers" in query:
        return get_risk_customers(df)
    elif "loss" in query or "revenue at risk" in query:
        return get_total_expected_loss(df)
    elif "roi" in query or "net savings" in query or "effectiveness" in query:
        return get_net_expected_savings(df)
    elif "drivers" in query or "root cause" in query or "main drivers" in query:
        return get_churn_drivers(df_drivers)
    else:
        return "I can answer questions about the **churn rate**, **potential loss**, **net savings (ROI)**, and **top risk customers** (all based on current filters and simulation settings)."

# --- 7. Layout and UI Components ---

st.title("Telco Churn Analytics Workbench: Predictive & Dynamic")

# --- Initial Filter Application (run once on load or filter change) ---
# We use st.session_state to store filter values and trigger recalculation

# Initialize session state for filters if they don't exist
if 'contract_filter' not in st.session_state:
    st.session_state.contract_filter = df_insights['Contract'].unique().tolist()
    st.session_state.service_filter = df_insights['InternetService'].unique().tolist()
    st.session_state.tenure_filter = [int(df_insights['tenure'].min()), int(df_insights['tenure'].max())]
    st.session_state.medium_risk = 0.35
    st.session_state.high_risk = 0.65
    st.session_state.cost_20_pct = 100.0
    st.session_state.cost_streaming = 50.0
    st.session_state.cost_security = 30.0
    st.session_state.min_roi = 5.0
    st.session_state.competitor_multiplier = 0.0

# Run the initial filter application to populate st.session_state.df_filtered
apply_filters()

# --- 7.1 KPI Section (Current State) ---
st.subheader("Current Segment Performance & Expected ROI")
render_kpis(st.session_state.df_filtered)

st.markdown("---")

# --- 7.2 Main Content Columns (Visualization and Chatbot/Deep Dive) ---

col_viz, col_sidebar = st.columns([2, 1])

# --- 7.2.1 Sidebar/Control Column (Simulation Parameters) ---
with col_sidebar:
    st.header("Strategic Simulation & Controls")
    
    st.markdown("### 1. Dynamic Data Filtering :mag:")
    
    st.multiselect(
        'Contract Type',
        options=df_insights['Contract'].unique().tolist(),
        default=st.session_state.contract_filter,
        key='contract_filter',
        on_change=apply_filters
    )
    
    st.multiselect(
        'Internet Service',
        options=df_insights['InternetService'].unique().tolist(),
        default=st.session_state.service_filter,
        key='service_filter',
        on_change=apply_filters
    )
    
    st.slider(
        'Tenure (Months)',
        min_value=int(df_insights['tenure'].min()),
        max_value=int(df_insights['tenure'].max()),
        value=st.session_state.tenure_filter,
        key='tenure_filter',
        on_change=apply_filters
    )
    
    st.markdown("---")
    
    st.markdown("### 2. Risk & Retention Simulation :rocket:")
    
    st.number_input(
        'Medium Risk Prob. (>)',
        min_value=0.01, max_value=0.98, step=0.05,
        value=st.session_state.medium_risk,
        key='medium_risk',
        on_change=apply_filters
    )
    
    st.number_input(
        'High Risk Prob. (>)',
        min_value=0.02, max_value=0.99, step=0.05,
        value=st.session_state.high_risk,
        key='high_risk',
        on_change=apply_filters
    )
    
    st.number_input(
        'Offer 1 (20% Disc.) Cost ($)',
        min_value=0.0, step=10.0,
        value=st.session_state.cost_20_pct,
        key='cost_20_pct',
        on_change=apply_filters
    )
    
    st.number_input(
        'Offer 2 (Free Streaming) Cost ($)',
        min_value=0.0, step=10.0,
        value=st.session_state.cost_streaming,
        key='cost_streaming',
        on_change=apply_filters
    )
    
    st.number_input(
        'Offer 3 (Free Security) Cost ($)',
        min_value=0.0, step=10.0,
        value=st.session_state.cost_security,
        key='cost_security',
        on_change=apply_filters
    )
    
    st.number_input(
        'Minimum Acceptable ROI per Customer ($)',
        min_value=0.0, step=5.0,
        value=st.session_state.min_roi,
        key='min_roi',
        on_change=apply_filters
    )
    
    st.slider(
        'Competitive Pressure Multiplier (Fiber/M2M)',
        min_value=0.0, max_value=1.0, step=0.05,
        value=st.session_state.competitor_multiplier,
        key='competitor_multiplier',
        on_change=apply_filters
    )
    
    st.markdown("---")
    
    st.markdown("### 3. Key Driver Impact Analysis :dart:")

    driver_options = ['TechSupport', 'InternetService', 'Contract', 'Gender']
    impact_driver_select = st.selectbox(
        'Select Driver to Improve:',
        options=driver_options,
        key='impact_driver'
    )
    
    impact_reduction_slider = st.slider(
        'Churn Reduction Factor (%)',
        min_value=0.0, max_value=0.5, step=0.05, format='%.0f%%',
        key='impact_reduction'
    )
    
    # --- Impact Analysis Logic (Run when button is clicked) ---
    def handle_impact_analysis():
        """Simulates the impact of improving a key driver."""
        
        # 1. Get the current filtered data (pre-impact)
        df_original_filtered = st.session_state.df_filtered.copy()
        
        # 2. Get simulation parameters from UI/Session State
        driver = st.session_state.impact_driver
        reduction_factor = st.session_state.impact_reduction
        
        if reduction_factor == 0.0:
            st.session_state.impact_result = "Set a reduction factor > 0% to run the simulation."
            st.session_state.df_simulated_kpis = None
            return

        # 3. Create a simulated DataFrame copy
        df_simulated = df_original_filtered.copy()
        
        # --- Apply Impact Simulation ---
        if driver == 'TechSupport':
            target_condition = (df_simulated['TechSupport'] == False)
        elif driver == 'InternetService':
            target_condition = (df_simulated['InternetService'] == 'Fiber optic')
        elif driver == 'Contract':
            target_condition = (df_simulated['Contract'] == 'Month-to-month')
        else: # Gender
            target_condition = (df_simulated['Gender'] == 'Male')
            
        # Apply the reduction factor to the churn probability for the target segment
        df_simulated.loc[target_condition, 'ChurnProbability'] = df_simulated['ChurnProbability'] * (1 - reduction_factor)
        df_simulated['ChurnProbability'] = df_simulated['ChurnProbability'].clip(0.01, 0.99)
        
        # 4. Re-run the core analysis (Segmentation, Expected Loss, ROI) on the simulated DF
        simulation_params = {
            'medium_risk': st.session_state.medium_risk,
            'high_risk': st.session_state.high_risk,
            'cost_20_pct': st.session_state.cost_20_pct,
            'cost_streaming': st.session_state.cost_streaming,
            'cost_security': st.session_state.cost_security,
            'min_roi': st.session_state.min_roi,
            'competitor_multiplier': st.session_state.competitor_multiplier
        }
        df_final_simulated = apply_filters(df_input=df_simulated, simulation_params=simulation_params)
        
        # 5. Calculate and store the final comparison
        original_loss = df_original_filtered['ExpectedRevenueLoss'].sum()
        simulated_loss = df_final_simulated['ExpectedRevenueLoss'].sum()
        
        value_of_improvement = original_loss - simulated_loss
        
        if value_of_improvement < 0:
            impact_text = f"Warning: Simulation resulted in a net **increase** in potential loss by ${-value_of_improvement:,.0f}."
        else:
            impact_text = f"Value of Improvement (Loss Avoided): **${value_of_improvement:,.0f}**"

        st.session_state.impact_result = f"""
            --- Key Driver Impact Analysis: **{driver} Improvement** ---
            Original Potential Loss: ${original_loss:,.0f}
            Simulated Potential Loss: ${simulated_loss:,.0f}
            
            {impact_text}
        """
        st.session_state.df_simulated_kpis = df_final_simulated

    st.button("Simulate Improvement", type="primary", on_click=handle_impact_analysis)

    st.markdown("#### Simulation Results")
    if 'impact_result' in st.session_state and st.session_state.impact_result:
        st.info(st.session_state.impact_result)
    else:
        st.info("Click 'Simulate Improvement' above to see the value of improving a key driver.")

# --- 7.2.2 Main Visualization Column ---
with col_viz:
    
    st.markdown("### Key Churn Visualization :chart_with_upwards_trend:")
    
    viz_drivers = ['Contract', 'InternetService', 'RiskSegment', 'MonthlyCharges vs Tenure', 'Time-Based Churn Trend']
    viz_dropdown = st.selectbox(
        'Analyze Driver:',
        options=viz_drivers,
        key='viz_driver'
    )
    
    render_visualization(st.session_state.df_filtered, st.session_state.viz_driver)
    
    st.markdown("---")
    
    # --- Deep Dive Table ---
    st.markdown("### Deep Dive: Top 10 Filtered Customers :client:")
    
    df_filtered = st.session_state.df_filtered
    if df_filtered.empty:
        st.warning("No customers in this segment for Deep Dive analysis.")
    else:
        display_df = df_filtered[['customerID', 'RiskSegment', 'tenure', 'MonthlyCharges', 'ExpectedRevenueLoss', 'NetExpectedSavings', 'OptimalOffer']].head(10)
        
        st.dataframe(display_df, hide_index=True)

# --- 7.3 Simulated KPI Results ---
st.markdown("---")
st.subheader("Simulated Scenario KPI Results (Feature 3 Output)")
if 'df_simulated_kpis' in st.session_state and st.session_state.df_simulated_kpis is not None:
    render_kpis(st.session_state.df_simulated_kpis, is_simulated=True)
else:
    st.info("Run the **Key Driver Impact Analysis** simulation to populate the results above.")

# --- 7.4 Chatbot Interface ---
st.markdown("---")
st.header("Your Churn Friend (Actionable Analytics) :robot_face:")

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = ["**Your Churn Friend:** Define your segment using the controls! I'll tell you the **optimal offer** and **ROI** needed to maximize retention value."]

chat_container = st.container(height=250)
with chat_container:
    for message in st.session_state.chat_history:
        st.markdown(message)
    
st.text_input(
    "Ask a question",
    placeholder="e.g., 'What is the net savings for this segment?'",
    key="chat_input",
    on_change=handle_chat_query # Trigger chat response on enter/focus loss
)
st.button("Send Query", type="secondary", on_click=handle_chat_query)

# Final trigger to ensure initial load:
# The apply_filters() call at the top ensures the first render is correct.
