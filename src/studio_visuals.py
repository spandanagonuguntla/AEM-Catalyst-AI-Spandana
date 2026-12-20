import numpy as np
import plotly.graph_objects as go


# ==================================================
# PASTEL COLOUR PALETTE
# ==================================================
TEAL = "#365E68"
MINT = "#9DDDC6"
BLUE = "#A8CFF0"
LAVENDER = "#C8B8ED"
PEACH = "#F5BEA5"
TEAL = "#365E68"
PALETTE =[
    MINT,
    BLUE,
    LAVENDER,
    PEACH,
    TEAL
]

# ==================================================
# 3D RECTANGULAR COMPONENT
# ==================================================

def add_block(
    fig, center, size, color, name, opacity=1.0
):

    x, y, z = center
    a, b, c = np.asarray(size) / 2

    vertices = np.array([
        [x-a, y-b, z-c],
        [x+a, y-b, z-c],
        [x+a, y+b, z-c],
        [x-a, y+b, z-c],
        [x-a, y-b, z+c],
        [x+a, y-b, z+c],
        [x+a, y+b, z+c],
        [x-a, y+b, z+c],
    ])

    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ])

    fig.add_trace(go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color=color,
        opacity=opacity,
        name=name,
        flatshading=True,
        hovertemplate=name + "<extra></extra>",
        lighting=dict(
            ambient=0.75,
            diffuse=0.65,
            specular=0.3,
            roughness=0.5,
        ),
        showlegend=False,
    ))


# ==================================================
# SMOOTH 3D SPHERES
# ==================================================

def add_sphere(fig, center, radius, color):

    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi, 30)

    x = center[0] + radius * np.outer(
        np.cos(u), np.sin(v)
    )

    y = center[1] + radius * np.outer(
        np.sin(u), np.sin(v)
    )

    z = center[2] + radius * np.outer(
        np.ones(len(u)), np.cos(v)
    )

    fig.add_trace(go.Surface(
        x=x,
        y=y,
        z=z,
        surfacecolor=np.zeros_like(z),
        colorscale=[[0, color], [1, color]],
        cmin=0,
        cmax=1,
        showscale=False,
        showlegend=False,
        hoverinfo="skip",
        lighting=dict(
            ambient=0.85,
            diffuse=0.45,
            specular=0.35,
            roughness=0.4,
        ),
        lightposition=dict(
            x=100,
            y=-100,
            z=150,
        ),
    ))


# ==================================================
# COMMON 3D DESIGN
# ==================================================

def finish_3d(fig, height=420):

    fig.update_layout(
        height=height,

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        margin=dict(
            l=0, r=0, t=10, b=0
        ),

        showlegend=False,

        font=dict(
            family="Inter, Arial, sans-serif",
            color=TEAL,
            size=13,
        ),

        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),

            bgcolor="rgba(0,0,0,0)",

            aspectmode="data",

            camera=dict(
                eye=dict(
                    x=1.7,
                    y=1.7,
                    z=1.25,
                )
            ),
        ),
    )

    return fig


# ==================================================
# AEM WATER ELECTROLYZER
# ==================================================

def electrolyzer_figure(
    exploded=False,
    show_bubbles=True,
    show_ions=True,
    *,
    explode=None,
    exploded_view=None,
):

    if explode is not None:
        exploded = explode

    if exploded_view is not None:
        exploded = exploded_view

    fig = go.Figure()

    distance = 1.2 + 0.7 * float(exploded)

    # Cathode compartment
    add_block(
        fig,
        (-distance / 2, 0, 0.9),
        (distance, 1.75, 1.7),
        BLUE,
        "Cathode compartment",
        0.12,
    )

    # Anode compartment
    add_block(
        fig,
        (distance / 2, 0, 0.9),
        (distance, 1.75, 1.7),
        PEACH,
        "Anode compartment",
        0.12,
    )

    # Anion exchange membrane
    add_block(
        fig,
        (0, 0, 0.9),
        (0.25, 1.8, 1.8),
        LAVENDER,
        "Anion exchange membrane",
    )

    # Cathode electrode
    add_block(
        fig,
        (-distance, 0, 0.9),
        (0.22, 1.8, 1.8),
        MINT,
        "Cathode",
    )

    # Anode electrode
    add_block(
        fig,
        (distance, 0, 0.9),
        (0.22, 1.8, 1.8),
        PEACH,
        "Anode",
    )

    # HER catalyst layer
    add_block(
        fig,
        (-distance + 0.15, 0, 0.9),
        (0.08, 1.5, 1.5),
        "#65B6A1",
        "HER catalyst layer",
    )

    # OER catalyst layer
    add_block(
        fig,
        (distance - 0.15, 0, 0.9),
        (0.08, 1.5, 1.5),
        "#D68B67",
        "Ni-Fe-Co OER catalyst layer",
    )

    # Lightweight gas bubble visualization
    if show_bubbles:

        fig.add_trace(go.Scatter3d(
            x=[-distance + 0.35] * 8,
            y=np.linspace(-0.55, 0.55, 8),
            z=np.linspace(0.3, 1.7, 8),
            mode="markers",
            marker=dict(
                size=6,
                color=MINT,
            ),
            name="Hydrogen",
        ))

        fig.add_trace(go.Scatter3d(
            x=[distance - 0.35] * 4,
            y=np.linspace(-0.5, 0.5, 4),
            z=np.linspace(0.4, 1.6, 4),
            mode="markers",
            marker=dict(
                size=7,
                color=PEACH,
            ),
            name="Oxygen",
        ))

    # Hydroxide transport
    if show_ions:

        fig.add_trace(go.Scatter3d(
            x=[-0.8, 0, 0.8],
            y=[-1.0, -1.0, -1.0],
            z=[1.05, 1.05, 1.05],
            mode="lines+text",
            text=["", "OH⁻ →", ""],
            textposition="top center",
            line=dict(
                color="#389D87",
                width=5,
            ),
        ))

    # Cell labels
    fig.add_trace(go.Scatter3d(
        x=[-distance, 0, distance],
        y=[0, 0, 0],
        z=[2.1, 2.1, 2.1],
        mode="text",
        text=[
            "H₂ · Cathode (−)",
            "AEM",
            "O₂ · Anode (+)",
        ],
        textfont=dict(
            size=13,
            color=TEAL,
        ),
    ))

    return finish_3d(fig)

# ==================================================
# Ni-Fe-Co CATALYST COMPOSITION MODEL
# ==================================================

def catalyst_figure(ni, fe, co):

    fractions = np.asarray([ni, fe, co], dtype=float)
    fractions = fractions / fractions.sum()

    raw_counts = fractions * 27
    counts = np.floor(raw_counts).astype(int)

    remainder = 27 - counts.sum()
    order = np.argsort(-(raw_counts - counts))
    counts[order[:remainder]] += 1

    colors = np.repeat(
        [MINT, BLUE, LAVENDER], counts
    )

    rng = np.random.default_rng(42)
    rng.shuffle(colors)

    positions = np.array([
        (x, y, z)
        for x in range(3)
        for y in range(3)
        for z in range(3)
    ])

    fig = go.Figure(go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode="markers",
        marker=dict(
            size=18,
            color=colors.tolist(),
        ),
        hoverinfo="skip",
    ))

    return finish_3d(fig, height=320)
def catalyst_html(ni, fe, co):

    import json

    fractions = np.asarray([ni, fe, co], dtype=float)
    fractions = fractions / fractions.sum()

    raw = fractions * 27
    counts = np.floor(raw).astype(int)

    remainder = 27 - counts.sum()
    order = np.argsort(-(raw - counts))

    counts[order[:remainder]] += 1

    colors = np.repeat(
        ["#78C5A9", "#8DB9E3", "#B6A1E2"],
        counts,
    )

    rng = np.random.default_rng(42)
    rng.shuffle(colors)

    particles = []

    for i, position in enumerate([
        (x, y, z)
        for x in range(-1, 2)
        for y in range(-1, 2)
        for z in range(-1, 2)
    ]):

        particles.append({
            "x": position[0],
            "y": position[1],
            "z": position[2],
            "color": colors[i],
        })

    html = """
    <html>

    <body style="
        margin:0;
        text-align:center;
        font-family:Segoe UI, sans-serif;
    ">

    <canvas id="model" width="600" height="300"
        style="width:100%; max-height:270px;
        cursor:grab; touch-action:none;">
    </canvas>

    <p style="font-size:12px; color:#61736E;">
        Drag the model to rotate
    </p>

    <script>

    const canvas = document.getElementById("model");
    const ctx = canvas.getContext("2d");

    const particles = __PARTICLES__;

    let yaw = 0.6;
    let pitch = -0.4;
    let dragging = false;

    function draw() {

        ctx.clearRect(0, 0, 600, 300);

        const points = particles.map(p => {

            const x =
                p.x * Math.cos(yaw)
                + p.z * Math.sin(yaw);

            const z =
                -p.x * Math.sin(yaw)
                + p.z * Math.cos(yaw);

            const y =
                p.y * Math.cos(pitch)
                - z * Math.sin(pitch);

            const depth =
                p.y * Math.sin(pitch)
                + z * Math.cos(pitch);

            return {
                x: 300 + x * 65,
                y: 145 + y * 65,
                depth: depth,
                color: p.color
            };
        });

        points.sort(
            (a, b) => a.depth - b.depth
        );

        points.forEach(p => {

            const radius = 26;

            const gradient =
                ctx.createRadialGradient(
                    p.x - 9,
                    p.y - 9,
                    1,
                    p.x,
                    p.y,
                    radius
                );

            gradient.addColorStop(0, "#FFFFFF");
            gradient.addColorStop(0.35, p.color);
            gradient.addColorStop(0.75, p.color);
            gradient.addColorStop(1, "#49636B");

            ctx.fillStyle = gradient;

            ctx.beginPath();

            ctx.arc(
                p.x,
                p.y,
                radius,
                0,
                Math.PI * 2
            );

            ctx.fill();
        });
    }

    canvas.addEventListener("pointerdown", e => {

        dragging = true;

        canvas.setPointerCapture(e.pointerId);
    });

    canvas.addEventListener("pointerup", () => {
        dragging = false;
    });

    canvas.addEventListener("pointercancel", () => {
        dragging = false;
    });

    canvas.addEventListener("pointermove", e => {

        if (!dragging) return;

        yaw += e.movementX * 0.01;
        pitch += e.movementY * 0.01;

        draw();
    });

    draw();

    </script>
    </body>
    </html>
    """

    return html.replace(
        "__PARTICLES__",
        json.dumps(particles),
    )