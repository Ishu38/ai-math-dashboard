import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="AI Math Week 1: Fundamentals", layout="wide")

st.sidebar.title("Week 1 Curriculum")
topic = st.sidebar.radio("Select a Topic:", [
    "Introduction",
    "Calculus: Derivatives & Gradients",
    "Calculus: Partial Derivatives",
    "Linear Algebra: Vectors & Dot Product",
    "Linear Algebra: Matrices & Transformations",
    "Statistics: Descriptive Stats",
    "Statistics: Normal Distribution",
    "Trigonometry: Sines, Cosines & Waves"
])

if topic == "Introduction":
    st.title("Week 1: The Building Blocks of AI")
    st.write("""
    Welcome to Week 1! This interactive dashboard is designed to help you visually and intuitively 
    understand the fundamental math concepts required for AI & Machine Learning.
    
    Use the sidebar to navigate through the topics. Each section contains interactive simulations 
    that allow you to change parameters and immediately see the results. This builds intuition!
    """)
    st.info("👈 Select a topic from the sidebar to start learning!")

elif topic == "Calculus: Derivatives & Gradients":
    st.title("Derivatives: The Rate of Change")
    st.write("""
    In Calculus, a **derivative** measures how much a function's output changes when its input changes. 
    Visually, it represents the **slope** of the tangent line to the function at a specific point.
    In AI, we use derivatives (gradients) to know which direction to change our model's weights to minimize errors.
    """)
    
    st.subheader("Interactive Simulation: f(x) = x²")
    
    x_val = st.slider("Choose an x value to find the derivative (slope) at that point:", min_value=-5.0, max_value=5.0, value=2.0, step=0.1)
    
    # Function and derivative
    def f(x): return x**2
    def df(x): return 2*x
    
    x = np.linspace(-6, 6, 400)
    y = f(x)
    
    # Tangent line: y - y1 = m(x - x1)  =>  y = m(x - x1) + y1
    m = df(x_val)
    y1 = f(x_val)
    tangent_y = m * (x - x_val) + y1
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='f(x) = x²'))
    fig.add_trace(go.Scatter(x=x, y=tangent_y, mode='lines', name=f'Tangent at x={x_val} (Slope={m:.2f})', line=dict(dash='dash', color='red')))
    fig.add_trace(go.Scatter(x=[x_val], y=[y1], mode='markers', name=f'Point ({x_val}, {y1:.2f})', marker=dict(color='red', size=10)))
    
    fig.update_layout(yaxis_range=[-5, 30], xaxis_title="x", yaxis_title="y", height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    st.write(f"**Interpretation:** At x = {x_val}, the value of the function is {y1:.2f}. The slope of the curve at this exact point is **{m:.2f}**. This slope tells us that if we increase x slightly, y will change approximately {m:.2f} times as much.")

elif topic == "Calculus: Partial Derivatives":
    st.title("Partial Derivatives: Moving in Multiple Dimensions")
    st.write("""
    When dealing with functions of multiple variables (like f(x, y)), a **partial derivative** measures how the function changes 
    if we change *one* variable while keeping the others constant. AI models have millions of parameters, so we compute 
    partial derivatives for each parameter.
    """)
    
    st.subheader("Interactive Simulation: f(x, y) = x² + y² (A Paraboloid)")
    
    col1, col2 = st.columns(2)
    with col1:
        x_val = st.slider("Select x-coordinate:", -5.0, 5.0, 2.0, 0.5)
    with col2:
        y_val = st.slider("Select y-coordinate:", -5.0, 5.0, 2.0, 0.5)
        
    x = np.linspace(-5, 5, 50)
    y = np.linspace(-5, 5, 50)
    X, Y = np.meshgrid(x, y)
    Z = X**2 + Y**2
    
    z_val = x_val**2 + y_val**2
    df_dx = 2 * x_val
    df_dy = 2 * y_val
    
    fig = go.Figure(data=[go.Surface(z=Z, x=X, y=Y, colorscale='Viridis', opacity=0.7)])
    fig.add_trace(go.Scatter3d(x=[x_val], y=[y_val], z=[z_val], mode='markers', name='Selected Point', marker=dict(color='red', size=8)))
    
    fig.update_layout(scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='f(x, y)'), height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    st.write(f"At point (x={x_val}, y={y_val}):")
    st.write(f"- Partial derivative with respect to x (df/dx) = **{df_dx}**. (Slope moving along the x-axis)")
    st.write(f"- Partial derivative with respect to y (df/dy) = **{df_dy}**. (Slope moving along the y-axis)")

elif topic == "Linear Algebra: Vectors & Dot Product":
    st.title("Vectors & The Dot Product")
    st.write("""
    **Vectors** represent quantities with both magnitude (length) and direction. In AI, a vector often represents a single data point 
    (e.g., pixel values of an image). 
    The **Dot Product** is a mathematical operation that takes two vectors and returns a single number. It measures how "aligned" or similar two vectors are.
    """)
    
    st.subheader("Interactive Simulation: 2D Vectors")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("Vector A")
        vA_x = st.slider("A_x", -10, 10, 3)
        vA_y = st.slider("A_y", -10, 10, 4)
    with col2:
        st.write("Vector B")
        vB_x = st.slider("B_x", -10, 10, 4)
        vB_y = st.slider("B_y", -10, 10, 0)
        
    dot_product = vA_x * vB_x + vA_y * vB_y
    mag_A = np.sqrt(vA_x**2 + vA_y**2)
    mag_B = np.sqrt(vB_x**2 + vB_y**2)
    
    # Cosine of angle
    if mag_A > 0 and mag_B > 0:
        cos_theta = dot_product / (mag_A * mag_B)
        cos_theta = max(min(cos_theta, 1.0), -1.0)
        angle = np.degrees(np.arccos(cos_theta))
    else:
        angle = 0
        
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, vA_x], y=[0, vA_y], mode='lines+markers', name='Vector A', line=dict(color='blue', width=4)))
    fig.add_trace(go.Scatter(x=[0, vB_x], y=[0, vB_y], mode='lines+markers', name='Vector B', line=dict(color='green', width=4)))
    
    fig.add_annotation(x=vA_x, y=vA_y, text="A", showarrow=False, font=dict(color="blue", size=16), xshift=10, yshift=10)
    fig.add_annotation(x=vB_x, y=vB_y, text="B", showarrow=False, font=dict(color="green", size=16), xshift=10, yshift=10)
    
    fig.update_layout(xaxis_range=[-12, 12], yaxis_range=[-12, 12], width=600, height=600, showlegend=True)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### Computations:")
    st.write(f"- **Dot Product (A • B):** ({vA_x} × {vB_x}) + ({vA_y} × {vB_y}) = **{dot_product}**")
    st.write(f"- **Angle between A and B:** {angle:.2f}°")
    
    if dot_product > 0:
        st.success("The dot product is positive! This means the vectors are pointing generally in the same direction (angle < 90°).")
    elif dot_product < 0:
        st.warning("The dot product is negative! This means the vectors are pointing generally in opposite directions (angle > 90°).")
    else:
        st.info("The dot product is zero! This means the vectors are exactly perpendicular (orthogonal, angle = 90°).")

elif topic == "Linear Algebra: Matrices & Transformations":
    st.title("Matrices as Transformations")
    st.write("""
    A **Matrix** isn't just a spreadsheet of numbers; it's a set of instructions for a **transformation** (like stretching, squishing, or rotating space). 
    In Neural Networks, a layer's "weights" form a matrix that transforms the input data to extract meaningful patterns.
    """)
    
    st.subheader("Interactive Simulation: Transforming a Grid")
    
    st.write("Modify the values of the 2x2 Transformation Matrix:")
    col1, col2, col3, col4 = st.columns(4)
    with col1: a = st.number_input("Top Left", value=1.0, step=0.1)
    with col2: b = st.number_input("Top Right", value=0.0, step=0.1)
    with col3: c = st.number_input("Bottom Left", value=0.0, step=0.1)
    with col4: d = st.number_input("Bottom Right", value=1.0, step=0.1)
    
    matrix = np.array([[a, b], [c, d]])
    
    # Create a simple grid of points (a square)
    square_x = np.array([0, 1, 1, 0, 0])
    square_y = np.array([0, 0, 1, 1, 0])
    points = np.vstack((square_x, square_y)) # 2 x 5
    
    transformed_points = matrix @ points
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=square_x, y=square_y, mode='lines+markers', name='Original Square', line=dict(color='blue', dash='dash')))
    fig.add_trace(go.Scatter(x=transformed_points[0,:], y=transformed_points[1,:], mode='lines+markers', name='Transformed Shape', fill='toself', fillcolor='rgba(255, 0, 0, 0.3)', line=dict(color='red')))
    
    fig.update_layout(xaxis_range=[-5, 5], yaxis_range=[-5, 5], width=600, height=600)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, use_container_width=True)
    
    st.write(f"**Determinant:** {a*d - b*c:.2f} (This measures how much the area of the shape scales during the transformation).")

elif topic == "Statistics: Descriptive Stats":
    st.title("Descriptive Statistics: Understanding Data Spread")
    st.write("""
    Before feeding data to an AI model, we must understand its shape. **Mean** measures the center, **Variance** and **Standard Deviation** 
    measure how spread out the data points are.
    """)
    
    st.subheader("Interactive Simulation: Creating a Dataset")
    st.write("Adjust the sliders to generate a random dataset and observe how the statistics change.")
    
    n_points = st.slider("Number of Data Points", 10, 1000, 100)
    spread = st.slider("Spread (Standard Deviation multiplier)", 1.0, 10.0, 5.0)
    center = st.slider("Center (Mean shift)", -50.0, 50.0, 0.0)
    
    np.random.seed(42) # For somewhat consistent interactive feel
    data = (np.random.randn(n_points) * spread) + center
    
    mean = np.mean(data)
    variance = np.var(data)
    std_dev = np.std(data)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean", f"{mean:.2f}")
    col2.metric("Variance", f"{variance:.2f}")
    col3.metric("Standard Deviation", f"{std_dev:.2f}")
    
    fig = px.histogram(data, nbins=30, title="Histogram of Data Points", color_discrete_sequence=['indigo'])
    fig.add_vline(x=mean, line_dash="dash", line_color="red", annotation_text="Mean")
    fig.add_vrect(x0=mean - std_dev, x1=mean + std_dev, fillcolor="red", opacity=0.2, line_width=0, annotation_text="±1 Std Dev")
    
    st.plotly_chart(fig, use_container_width=True)

elif topic == "Statistics: Normal Distribution":
    st.title("The Normal (Gaussian) Distribution")
    st.write("""
    The **Normal Distribution** (bell curve) is the most important probability distribution in statistics. 
    Many AI algorithms assume data follows this shape. The shape is entirely determined by its **Mean** (center) and **Standard Deviation** (width).
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        mu = st.slider("Mean (μ): Shifts the center", -10.0, 10.0, 0.0, 0.5)
    with col2:
        sigma = st.slider("Standard Deviation (σ): Changes the width", 0.1, 5.0, 1.0, 0.1)
        
    x = np.linspace(-15, 15, 500)
    y = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', fill='tozeroy', name=f'N({mu}, {sigma}²)'))
    
    fig.update_layout(xaxis_range=[-15, 15], yaxis_range=[0, 1.2], height=500, xaxis_title="Value", yaxis_title="Probability Density")
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("Notice that the total area under the curve is always exactly 1.0. When you make it wider (increase σ), it has to get shorter!")

elif topic == "Trigonometry: Sines, Cosines & Waves":
    st.title("Trigonometry: Periodic Patterns & The Unit Circle")
    st.write("""
    Trigonometry isn't just for triangles! In AI, it's essential for analyzing repeating patterns (like audio, speech, or time-series data). 
    More importantly, **Sines and Cosines are the secret sauce behind Large Language Models** (like GPT and Gemini). 
    They use a technique called **Positional Encoding**—creating unique wave patterns to help the AI mathematically understand the exact order of words in a sentence!
    """)
    
    st.subheader("1. The Unit Circle: Where Sine and Cosine Come From")
    st.write("Every angle on a circle with a radius of 1 gives us a coordinate. The **x-coordinate is Cosine**, and the **y-coordinate is Sine**.")
    
    angle_deg = st.slider("Select an Angle (Degrees):", 0, 360, 45)
    angle_rad = np.radians(angle_deg)
    cos_val = np.cos(angle_rad)
    sin_val = np.sin(angle_rad)
    
    # Draw Unit Circle
    theta = np.linspace(0, 2*np.pi, 100)
    circle_x = np.cos(theta)
    circle_y = np.sin(theta)
    
    fig_circle = go.Figure()
    fig_circle.add_trace(go.Scatter(x=circle_x, y=circle_y, mode='lines', name='Unit Circle', line=dict(color='gray', dash='dash')))
    # Draw Triangle
    fig_circle.add_trace(go.Scatter(x=[0, cos_val, cos_val, 0], y=[0, 0, sin_val, 0], mode='lines', fill='toself', name='Triangle', fillcolor='rgba(0,176,246,0.3)', line=dict(color='blue')))
    # Draw Point
    fig_circle.add_trace(go.Scatter(x=[cos_val], y=[sin_val], mode='markers', name=f'Point ({cos_val:.2f}, {sin_val:.2f})', marker=dict(color='red', size=10)))
    
    fig_circle.update_layout(xaxis_range=[-1.5, 1.5], yaxis_range=[-1.5, 1.5], width=500, height=500, title=f"Angle: {angle_deg}°")
    fig_circle.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig_circle, use_container_width=False)
    
    st.write(f"- **Cosine (x-axis distance):** {cos_val:.2f}")
    st.write(f"- **Sine (y-axis distance):** {sin_val:.2f}")

    st.markdown("---")
    
    st.subheader("2. Sine Waves: Amplitude, Frequency, and Phase")
    st.write("When you unroll the unit circle over time, you get a wave. Let's manipulate its properties!")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        amp = st.slider("Amplitude (A): Height", 0.5, 3.0, 1.0, 0.1)
    with col2:
        freq = st.slider("Frequency (B): Speed/Squish", 0.5, 5.0, 1.0, 0.1)
    with col3:
        phase = st.slider("Phase (C): Shift Left/Right", -3.14, 3.14, 0.0, 0.1)
        
    x_wave = np.linspace(0, 4*np.pi, 400)
    y_wave = amp * np.sin(freq * x_wave + phase)
    
    fig_wave = go.Figure()
    fig_wave.add_trace(go.Scatter(x=x_wave, y=y_wave, mode='lines', name=f'y = {amp}*sin({freq}x + {phase})', line=dict(color='purple', width=3)))
    fig_wave.update_layout(xaxis_title="Time (or Position)", yaxis_title="Signal Value", yaxis_range=[-4, 4], height=400)
    
    st.plotly_chart(fig_wave, use_container_width=True)
    
    st.info("💡 **AI Connection:** In Transformers (like ChatGPT), different words in a sentence are assigned waves with different frequencies. By combining these waves, the AI can mathematically calculate how far apart two words are in a sentence!")
