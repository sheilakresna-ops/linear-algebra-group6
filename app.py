import math

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageOps


def vector_text(v):
    return "(" + ", ".join(f"{float(x):.6g}" for x in v) + ")"


def read_vector(label, dimension, defaults):
    st.markdown(f"**Vector {label}**")
    columns = st.columns(dimension)
    return np.array([
        column.number_input(
            f"{label}{axis}", min_value=-100.0, max_value=100.0,
            value=float(defaults[i]), step=0.5, key=f"{label}_{axis}_{dimension}"
        )
        for i, (column, axis) in enumerate(zip(columns, "xyz"))
    ])


def vector_plot(vectors, dimension):
    limit = max(1.0, max(float(np.max(np.abs(v))) for _, v, _ in vectors)) * 1.25
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d" if dimension == 3 else None)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if dimension == 3:
        ax.set_zlim(-limit, limit)
        ax.set_zlabel("z")
        ax.set_box_aspect((1, 1, 1))
    else:
        ax.set_aspect("equal")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axvline(0, color="gray", linewidth=0.8)
    for label, v, color in vectors:
        if dimension == 3:
            ax.quiver(0, 0, 0, *v, color=color, arrow_length_ratio=0.12, label=label)
            ax.text(*v, label, color=color)
        else:
            ax.quiver(0, 0, *v, angles="xy", scale_units="xy", scale=1,
                      color=color, width=0.008, label=label)
            ax.annotate(label, v, xytext=(5, 5), textcoords="offset points", color=color)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def vector_menu():
    st.header("Vector Operations and Visualization")
    operation = st.selectbox("Select an operation", [
        "Vector addition", "Vector subtraction", "Scalar multiplication",
        "Dot product", "Cross product", "Vector magnitude",
        "Angle between two vectors", "Vector projection"
    ])
    if operation == "Cross product":
        dimension = 3
        st.info("Cross products use three-dimensional vectors.")
    else:
        dimension = st.radio("Dimension", [2, 3], horizontal=True,
                             format_func=lambda n: f"{n}D")
    a = read_vector("A", dimension, [2, 1, 3])
    uses_b = operation not in ("Scalar multiplication", "Vector magnitude")
    b = read_vector("B", dimension, [1, 3, 2]) if uses_b else None
    vectors = [("A", a, "royalblue")]
    if uses_b:
        vectors.append(("B", b, "darkorange"))
    result = None
    scalar = None
    if operation == "Vector addition":
        st.latex(r"\mathbf{A}+\mathbf{B}")
        result = a + b
    elif operation == "Vector subtraction":
        st.latex(r"\mathbf{A}-\mathbf{B}")
        result = a - b
    elif operation == "Scalar multiplication":
        k = st.number_input("Scalar k", value=2.0, min_value=-20.0, max_value=20.0, step=0.5)
        st.latex(r"k\mathbf{A}")
        result = k * a
    elif operation == "Dot product":
        st.latex(r"\mathbf{A}\cdot\mathbf{B}=\sum_i A_i B_i")
        scalar = float(np.dot(a, b))
        if np.linalg.norm(b) > 0:
            projection = np.dot(a, b) / np.dot(b, b) * b
            vectors.append(("Projection of A on B", projection, "seagreen"))
    elif operation == "Cross product":
        st.latex(r"\mathbf{A}\times\mathbf{B}")
        result = np.cross(a, b)
    elif operation == "Vector magnitude":
        st.latex(r"\|\mathbf{A}\|=\sqrt{\sum_i A_i^2}")
        scalar = float(np.linalg.norm(a))
    elif operation == "Angle between two vectors":
        st.latex(r"\theta=\cos^{-1}\left(\frac{\mathbf{A}\cdot\mathbf{B}}{\|\mathbf{A}\|\|\mathbf{B}\|}\right)")
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            st.warning("The angle is undefined for a zero vector.")
        else:
            scalar = math.degrees(math.acos(float(np.clip(np.dot(a, b) / denom, -1, 1))))
    else:
        st.latex(r"\operatorname{proj}_{\mathbf B}\mathbf A=\frac{\mathbf A\cdot\mathbf B}{\mathbf B\cdot\mathbf B}\mathbf B")
        if np.dot(b, b) == 0:
            st.warning("Projection onto a zero vector is undefined.")
        else:
            result = np.dot(a, b) / np.dot(b, b) * b

    if result is not None:
        st.success(f"Result: {vector_text(result)}")
        vectors.append(("Result", result, "seagreen"))
    elif scalar is not None:
        unit = "Â°" if operation == "Angle between two vectors" else ""
        st.success(f"Result: {scalar:.8g}{unit}")
    st.subheader("Visualization")
    fig = vector_plot(vectors, dimension)
    st.pyplot(fig)
    plt.close(fig)


def translation(tx, ty):
    return np.array([[1., 0., tx], [0., 1., ty], [0., 0., 1.]])


def centered(matrix, cx, cy):
    return translation(cx, cy) @ matrix @ translation(-cx, -cy)


def transform_image(image, matrix):
    w, h = image.size
    corners = np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]])
    moved = (matrix @ corners)[:2, :]
    # A common canvas includes the original and the transformed image.
    xmin = math.floor(min(0, float(moved[0].min())))
    xmax = math.ceil(max(w, float(moved[0].max())))
    ymin = math.floor(min(0, float(moved[1].min())))
    ymax = math.ceil(max(h, float(moved[1].max())))
    # PIL maps destination coordinates back to the original image.
    inverse = np.linalg.inv(matrix) @ translation(xmin, ymin)
    coeffs = tuple(inverse[:2, :].reshape(-1))
    transformed = image.transform(
        (xmax - xmin, ymax - ymin), Image.Transform.AFFINE, coeffs,
        resample=Image.Resampling.BICUBIC, fillcolor=(244, 247, 250)
    )
    return transformed, (xmin, xmax, ymin, ymax)


def example_image():
    image = Image.new("RGB", (480, 320), "#e8efff")
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 50, 430, 270), outline="#172554", width=5)
    draw.polygon([(80, 95), (280, 95), (280, 60), (410, 160),
                  (280, 260), (280, 225), (80, 225)], fill="#2563eb")
    draw.ellipse((90, 110, 140, 160), fill="#f9c74f")
    return image


def geometry_menu():
    st.header("Geometric Transformations")
    st.caption("Upload an image or try the built-in example. Coordinates use x to the right and y downward.")
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
    if uploaded is None:
        image = example_image()
    else:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        except Exception:
            st.error("This image could not be opened. Please try another file.")
            return
    if max(image.size) > 800:
        image.thumbnail((800, 800))
        st.caption("Image resized to a maximum of 800 pixels for smooth interactive visualization.")
    w, h = image.size
    cx, cy = w / 2, h / 2
    operation = st.selectbox("Select a transformation", [
        "Rotation", "Scaling", "Reflection", "Shearing", "Translation"
    ])
    if operation == "Rotation":
        angle = st.slider("Rotation angle (degrees, clockwise)", -180, 180, 45)
        t = math.radians(angle)
        base = np.array([[math.cos(t), -math.sin(t), 0],
                         [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        matrix = centered(base, cx, cy)
    elif operation == "Scaling":
        sx = st.slider("Horizontal scale", 0.1, 2.5, 1.5, 0.1)
        sy = st.slider("Vertical scale", 0.1, 2.5, 1.0, 0.1)
        matrix = centered(np.diag([sx, sy, 1.]), cx, cy)
    elif operation == "Reflection":
        axis = st.radio("Reflection axis through image center", ["Vertical", "Horizontal", "Both"])
        sx = -1. if axis in ("Vertical", "Both") else 1.
        sy = -1. if axis in ("Horizontal", "Both") else 1.
        matrix = centered(np.diag([sx, sy, 1.]), cx, cy)
    elif operation == "Shearing":
        direction = st.radio("Shear direction", ["Horizontal", "Vertical"], horizontal=True)
        factor = st.slider("Shear factor", -1.5, 1.5, 0.5, 0.1)
        base = np.eye(3)
        if direction == "Horizontal":
            base[0, 1] = factor
        else:
            base[1, 0] = factor
        matrix = centered(base, cx, cy)
    else:
        tx = st.slider("Horizontal translation (px)", -w, w, w // 4)
        ty = st.slider("Vertical translation (px)", -h, h, h // 4)
        matrix = translation(tx, ty)

    st.subheader("Transformation matrix (homogeneous coordinates)")
    st.latex(r"\begin{bmatrix}x'\\y'\\1\end{bmatrix}=M\begin{bmatrix}x\\y\\1\end{bmatrix}")
    st.code(np.array2string(matrix, precision=5, suppress_small=True), language="text")
    transformed, (xmin, xmax, ymin, ymax) = transform_image(image, matrix)

    st.subheader("Image comparison")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(image, extent=(0, w, h, 0), origin="upper")
    axes[0].set_title("Original image")
    axes[1].imshow(transformed, extent=(xmin, xmax, ymax, ymin), origin="upper")
    axes[1].set_title("Transformed image")
    for ax in axes:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymax, ymin)
        ax.set_aspect("equal")
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        ax.add_patch(Rectangle((0, 0), w, h, fill=False, linestyle="--",
                               edgecolor="firebrick", linewidth=1.2))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("The dashed outline marks the original image bounds. The two plots use the same coordinate limits.")


st.set_page_config(
    page_title="Linear Algebra Explorer | Group 6",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e4efff, #fff0ed, #e5f6f3);
}
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
}
.hero {
    background: radial-gradient(circle at top right, #c7a46b 0%, transparent 45%),
                linear-gradient(135deg, #142b65, #484079, #b75c72);
    padding: 40px 25px;
    border-radius: 28px 28px 70px 15px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white !important;
    font-size: 42px;
    font-weight: 800;
}
.hero p {
    color: #f1f5ff;
    font-size: 18px;
}
.tag {
    background: rgba(255,255,255,0.18);
    padding: 12px 18px;
    border-radius: 30px;
    font-size: 14px;
}
.feature {
    padding: 25px 15px;
    text-align: center;
    border-radius: 30px 12px 30px 12px;
    margin-bottom: 15px;
    border: 1px solid #d1d9e6;
    color: #20345c;
}
.feature h3 {
    color: #20345c !important;
}
.feature p {
    color: #526078;
}
.team {
    background: linear-gradient(145deg, #edf2ff, #ffffff);
    border-radius: 35px 12px 35px 12px;
    padding: 25px;
    text-align: center;
    color: #20345c;
    margin-bottom: 15px;
}
.avatar {
    font-size: 65px;
}
.menu-card {
    padding: 25px;
    border-radius: 25px;
    margin-bottom: 15px;
    color: #20345c;
}
.menu-card h3 {
    color: #20345c !important;
}
.stButton > button {
    background: linear-gradient(90deg, #2365aa, #7744c8);
    color: white;
    border: none;
    border-radius: 30px;
    padding: 12px 20px;
    width: 100%;
}
.footer {
    text-align: center;
    color: #526078;
    padding: 30px 10px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

def change_page(page):
    st.session_state["menu"] = page

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Vector Operations and Visualization",
        "Geometric Transformations"
    ],
    key="menu"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**President University**")
st.sidebar.caption("Linear Algebra Final Project")
st.sidebar.caption("Group 9")

if menu == "Home":

    import base64
    from pathlib import Path

    logo_path = Path(__file__).parent / "assets" / "logo.jpg"
    logo_data = base64.b64encode(logo_path.read_bytes()).decode()

    st.markdown(f"""
    <div class="hero">
        <div class="tag">
            🎓 President University · Linear Algebra · Final Project · Group 9
        </div>
        <h1>Linear Algebra Explorer</h1>
        <p>Development and Deployment of an Interactive Web Application</p>
        <img src="data:image/jpeg;base64,{logo_data}"
             style="width:120px; background:white; padding:12px; border-radius:20px; margin-top:20px;">
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    This web application is our final project for the
    **Linear Algebra** course. It connects mathematical
    concepts, computation, graphical visualization,
    and web development. Explore vector operations
    in 2D and 3D and discover how matrices transform images.
    """)

    features = [
        ("🎛️", "Interactive",
         "Type values and drag sliders", "#edf2ff"),
        ("📈", "2D & 3D Plots",
         "Explore vector visualizations", "#e0f5f6"),
        ("🧮", "Mathematical Formulas",
         "Understand calculations in LaTeX", "#fff5d9"),
        ("🖼️", "Image Matrices",
         "Transform your own pictures", "#f1e9ff")
    ]

    cols = st.columns(2)

    for i, (icon, title, desc, color) in enumerate(features):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="feature" style="background:{color}">
                <div style="font-size:40px">{icon}</div>
                <h3>{title}</h3>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.header("👥 Our Team — Group 6")

    members = [
        ("Cut Naira Aqila", "004202500003"),
        ("Marsya Aurora", "004202500057"),
        ("Sheila Andara Kresna", "004202500107")
    ]

    cols = st.columns(3)

    for i, (col, (name, student_id)) in enumerate(zip(cols, members), start=1):
        with col:
            photo_path = Path(__file__).parent / "assets" / f"member{i}.jpeg"
            photo_data = base64.b64encode(photo_path.read_bytes()).decode()

            st.markdown(f"""
            <div class="team">
                <img src="data:image/jpeg;base64,{photo_data}"
                     style="width:130px; height:130px; object-fit:cover; border-radius:50%;">
                <h3>{name}</h3>
                <p>{student_id}</p>
                <p>President University</p>
            </div>
            """, unsafe_allow_html=True)

    st.header("🚀 Explore Our Features")

    st.markdown("""
    <div class="menu-card" style="background:#e0f5f6">
        <h3>📐 Vector Operations and Visualization</h3>
        <p>Enter vector components and explore calculations
        with 2D and 3D visualizations.</p>
        <p>Addition · Subtraction · Scalar Multiplication</p>
        <p>Dot Product · Cross Product · Magnitude</p>
        <p>Angle · Projection</p>
    </div>
    """, unsafe_allow_html=True)

    st.button(
        "Open Vector Menu →",
        on_click=change_page,
        args=("Vector Operations and Visualization",)
    )

    st.markdown("""
    <div class="menu-card" style="background:#f1e9ff">
        <h3>🔄 Geometric Transformations</h3>
        <p>Upload an image, choose a transformation,
        and explore its transformation matrix.</p>
        <p>Rotation · Scaling · Reflection</p>
        <p>Shearing · Translation</p>
    </div>
    """, unsafe_allow_html=True)

    st.button(
        "Open Transformation Menu →",
        on_click=change_page,
        args=("Geometric Transformations",)
    )

elif menu == "Vector Operations and Visualization":
    st.button("← Back to Home", on_click=change_page, args=("Home",))
    vector_menu()

else:
    st.button("← Back to Home", on_click=change_page, args=("Home",))
    geometry_menu()

st.markdown("""
<div class="footer">
    Built with Python · Streamlit · NumPy · Matplotlib · Pillow
    <br>GitHub · Streamlit Community Cloud
    <hr>
    © 2026 Group 9 | President University
    <br>Linear Algebra Final Project
</div>
""", unsafe_allow_html=True)