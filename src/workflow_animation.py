from pathlib import Path
from functools import lru_cache
import base64
import io


# ==================================================
# LOAD AND OPTIMIZE THE LABORATORY IMAGE
# ==================================================

@lru_cache(maxsize=2)
def load_lab_image(path, modified_ns):

    try:

        from PIL import Image

    except ImportError:

        data = Path(path).read_bytes()
        mime = "image/png"

    else:

        with Image.open(path) as image:

            image = image.convert("RGB")
            image.thumbnail((1440, 1440))

            buffer = io.BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=84,
            )

            data = buffer.getvalue()

        mime = "image/jpeg"

    encoded = base64.b64encode(data).decode("ascii")

    return f"data:{mime};base64,{encoded}"


# ==================================================
# INTERACTIVE AUTONOMOUS LABORATORY
# ==================================================

def create_workflow_animation():

    image_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "autonomous_lab.png"
    )

    if not image_path.exists():

        return """
        <p>
            Laboratory image not found.
            Save autonomous_lab.png inside
            the assets folder.
        </p>
        """

    image_uri = load_lab_image(
        str(image_path),
        image_path.stat().st_mtime_ns,
    )

    return LAB_HTML.replace(
        "__IMAGE__",
        image_uri,
    )


LAB_HTML = r"""
<!DOCTYPE html>

<html>
<head>

<meta charset="UTF-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Segoe UI, sans-serif;
    color: #234E4A;
    background: white;
}

.lab-container {
    max-width: 1050px;
    margin: auto;
}

.preview {
    position: relative;
    border-radius: 20px;
    overflow: hidden;
    background: #E9E3EB;
}

.scene {
    display: block;
    width: 100%;
    height: auto;
}

.overlay {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
}

.hotspot {
    position: absolute;
    transform: translate(-50%, -50%);
    border: 1px solid #FFFFFF99;
    background: #1B4543E8;
    color: white;
    padding: 8px 12px;
    font-family: inherit;
    font-size: 13px;
    border-radius: 10px;
    cursor: pointer;
    white-space: nowrap;
}

.hotspot.active {
    background: #176C5D;
    outline: 2px solid #B2FFE5;
    box-shadow: 0 0 12px #80FFD5;
}

.controls {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 15px;
}

.controls button {
    background: #E8F4EE;
    border: 1px solid #C8DED5;
    padding: 9px 15px;
    border-radius: 9px;
    color: #234E4A;
    font-family: inherit;
    cursor: pointer;
}

.controls button:first-child {
    background: #286A5E;
    color: white;
}

#status {
    margin-left: auto;
    font-size: 12px;
    color: #61736E;
}

.details {
    margin-top: 15px;
    background: #F1F8F5;
    border-radius: 14px;
    padding: 15px;
}

.details h3 {
    margin: 0 0 7px;
}

.details p {
    margin: 0;
    line-height: 1.6;
}

.progress-track {
    height: 5px;
    background: #DCE8E2;
    border-radius: 5px;
    margin-top: 12px;
    overflow: hidden;
}

#progressBar {
    height: 100%;
    width: 0;
    background: #49AE9B;
}

@media (max-width: 500px) {

    .hotspot {
        font-size: 10px;
        padding: 5px 7px;
    }

    #status {
        margin-left: 0;
    }
}

</style>

</head>

<body>

<div class="lab-container">

    <div class="preview">

        <!-- Background laboratory illustration -->

        <img
            class="scene"
            src="__IMAGE__"
            alt="Miniature autonomous electrocatalyst discovery laboratory"
        >

        <!-- Animated graphical overlay -->

        <svg class="overlay"
             viewBox="0 0 1752 897"
             preserveAspectRatio="xMidYMid meet">

            <defs>

                <radialGradient id="greenBubble">

                    <stop offset="0%"
                          stop-color="#FFFFFF"/>

                    <stop offset="35%"
                          stop-color="#BFF8E4"/>

                    <stop offset="100%"
                          stop-color="#46BFA6"/>

                </radialGradient>

                <radialGradient id="peachBubble">

                    <stop offset="0%"
                          stop-color="#FFFFFF"/>

                    <stop offset="40%"
                          stop-color="#FFE2D3"/>

                    <stop offset="100%"
                          stop-color="#EFAC8E"/>

                </radialGradient>

                <linearGradient id="sampleGradient">

                    <stop offset="0%"
                          stop-color="#E6FCFE"/>

                    <stop offset="45%"
                          stop-color="#71C7B9"/>

                    <stop offset="100%"
                          stop-color="#B2F3DD"/>

                </linearGradient>

            </defs>


            <!-- Sample transport and data paths -->

            <g fill="none"
               stroke="#DCFFF2"
               stroke-width="7"
               stroke-linecap="round"
               opacity="0.8">

                <path id="route0"
                    d="M340 707
                       C513 706 680 707 838 707"
                    visibility="hidden"
                />

                <path id="route1"
                    d="M1009 447
                       C1060 447 1070 406 1093 391
                       Q1150 355 1254 355"
                    visibility="hidden"
                />

                <path id="route2"
                    d="M1225 491
                       Q1320 437 1419 266"
                    visibility="hidden"
                />

                <path id="route3"
                    d="M1568 268
                       C1632 274 1652 347 1653 453
                       L1653 560
                       Q1626 671 1518 704
                       L370 704
                       Q132 714 103 586
                       Q90 504 99 410
                       Q110 287 220 269"
                    visibility="hidden"
                />

            </g>


            <!-- Highlight the active station -->

            <ellipse id="stationFocus"

                cx="355"
                cy="454"
                rx="224"
                ry="175"

                fill="#B9F4E3"
                fill-opacity="0.09"

                stroke="#D7FFF1"
                stroke-width="5"
                stroke-dasharray="10 13"

            />


            <!-- Moving catalyst sample -->

            <g id="sample">

                <ellipse
                    cx="0"
                    cy="10"
                    rx="19"
                    ry="8"
                    fill="#276D60"
                    opacity="0.3"
                />

                <rect
                    x="-15"
                    y="-35"
                    width="30"
                    height="42"
                    rx="8"
                    fill="url(#sampleGradient)"
                    stroke="#D9FFF6"
                    stroke-width="2"
                />

                <rect
                    x="-15"
                    y="-39"
                    width="30"
                    height="10"
                    rx="4"
                    fill="#FFFDF8"
                />

            </g>


            <!-- Moving information packet -->

            <g id="dataPacket">

                <circle
                    r="13"
                    fill="#80F2D3"
                    opacity="0.35"
                />

                <circle
                    r="6"
                    fill="#EDFFF8"
                    stroke="#52C6A9"
                    stroke-width="2"
                />

            </g>


            <!-- Hydrogen and oxygen bubbles -->

            <g id="gasBubbles"></g>

        </svg>


        <!-- Clickable laboratory stations -->

        <button class="hotspot"
                data-stage="0"
                style="left:20%; top:24%;"
                onclick="selectStage(0)">

            Sample Design

        </button>

        <button class="hotspot"
                data-stage="1"
                style="left:48%; top:21%;"
                onclick="selectStage(1)">

            AEM Test Cell

        </button>

        <button class="hotspot"
                data-stage="2"
                style="left:69%; top:65%;"
                onclick="selectStage(2)">

            GP Analysis

        </button>

        <button class="hotspot"
                data-stage="3"
                style="left:83%; top:13%;"
                onclick="selectStage(3)">

            AI Selection

        </button>

    </div>


    <!-- Animation playback controls -->

    <div class="controls">

        <button id="playButton"
                onclick="togglePlay()">

            Pause

        </button>

        <button onclick="nextStage()">

            Next Stage

        </button>

        <button onclick="restart()">

            Restart

        </button>

        <span id="status"></span>

    </div>

    <div class="progress-track">

        <div id="progressBar"></div>

    </div>

    <div class="details">

        <h3 id="stageTitle"></h3>

        <p id="stageDescription"></p>

    </div>

</div>


<script>

const stages = [

    {
        title: "Design of Experiments",

        description:
            "Select an initial catalyst composition "
            + "and transfer the illustrative sample "
            + "to the virtual laboratory.",

        focus: [355, 454, 224, 175],

        duration: 3400
    },

    {
        title: "Virtual Electrochemical Experiment",

        description:
            "The synthetic simulator evaluates the "
            + "candidate. Hydrogen and oxygen generation "
            + "are illustrated at their respective "
            + "electrodes.",

        focus: [846, 419, 189, 207],

        duration: 4200
    },

    {
        title: "Gaussian Process Analysis",

        description:
            "Synthetic observations update the surrogate "
            + "model, predicted catalyst performance "
            + "and predictive uncertainty.",

        focus: [1332, 495, 224, 143],

        duration: 3500
    },

    {
        title: "AI Experiment Selection",

        description:
            "Bayesian optimization or active learning "
            + "selects the next candidate and returns "
            + "the decision to the laboratory.",

        focus: [1417, 215, 181, 137],

        duration: 4600
    }
];


const get = id => document.getElementById(id);

const routes = stages.map(
    (_, i) => get("route" + i)
);

const buttons = document.querySelectorAll(
    ".hotspot"
);


// Animation state

let current = 0;
let elapsed = 0;
let cycles = 0;
let last = 0;
let frameId = 0;
let gasTime = 0;

let playing = !window.matchMedia(
    "(prefers-reduced-motion: reduce)"
).matches;


// Create gas bubble objects

const bubbleNodes = [];

for (let i = 0; i < 10; i++) {

    const bubble = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "circle"
    );

    bubble.setAttribute(
        "r",
        4 + (i % 3) * 1.5
    );

    bubble.setAttribute(
        "fill",
        i < 6
        ? "url(#greenBubble)"
        : "url(#peachBubble)"
    );

    get("gasBubbles").appendChild(bubble);

    bubbleNodes.push(bubble);
}


// Update laboratory stage information

function updateInfo() {

    const stage = stages[current];

    get("stageTitle").textContent =
        stage.title;

    get("stageDescription").textContent =
        stage.description;

    get("status").textContent =
        "Illustrative cycle " + (cycles + 1);

    get("playButton").textContent =
        playing ? "Pause" : "Play";

    buttons.forEach((button, i) => {

        button.classList.toggle(
            "active",
            i === current
        );

        button.setAttribute(
            "aria-pressed",
            String(i === current)
        );
    });


    const [cx, cy, rx, ry] = stage.focus;

    const highlight = get("stationFocus");

    highlight.setAttribute("cx", cx);
    highlight.setAttribute("cy", cy);
    highlight.setAttribute("rx", rx);
    highlight.setAttribute("ry", ry);


    routes.forEach((route, i) => {

        route.style.visibility =
            i === current
            ? "visible"
            : "hidden";
    });


    get("sample").style.visibility =
        current === 0
        ? "visible"
        : "hidden";

    get("dataPacket").style.visibility =
        current === 0
        ? "hidden"
        : "visible";
}


// Draw current animation frame

function paint() {

    const progress = Math.min(
        1,
        elapsed / stages[current].duration
    );

    const route = routes[current];

    const point = route.getPointAtLength(
        progress * route.getTotalLength()
    );


    get("sample").setAttribute(
        "transform",
        "translate("
        + point.x + " "
        + (point.y - 8) + ")"
    );

    get("dataPacket").setAttribute(
        "transform",
        "translate("
        + point.x + " "
        + point.y + ")"
    );


    get("progressBar").style.width =
        progress * 100 + "%";


    // Continuous gas evolution animation

    bubbleNodes.forEach((bubble, i) => {

        const phase =
            (gasTime / 2300 + i * 0.19) % 1;

        const x =
            (i < 6 ? 783 : 945)
            + Math.sin(phase * 5 + i) * 12;

        const y = 224 - phase * 142;

        bubble.setAttribute("cx", x);
        bubble.setAttribute("cy", y);

        bubble.setAttribute(
            "opacity",
            current === 1
            ? Math.max(0.05, 0.95 - phase)
            : 0.2
        );
    });
}


// Progress through the experiment cycle

function nextStage() {

    if (current === 3) {

        current = 1;
        cycles += 1;

    } else {

        current += 1;
    }

    elapsed = 0;

    updateInfo();
    paint();
}


// Lightweight animation loop

function animate(now) {

    frameId = 0;

    if (!playing || document.hidden) {

        last = 0;
        return;
    }

    if (!last) last = now;

    if (now - last >= 30) {

        const dt = Math.min(
            100,
            now - last
        );

        last = now;

        elapsed += dt;
        gasTime += dt;

        if (
            elapsed >= stages[current].duration
        ) {

            nextStage();

        } else {

            paint();
        }
    }

    frameId = requestAnimationFrame(animate);
}


function startAnimation() {

    if (
        playing &&
        !frameId &&
        !document.hidden
    ) {

        frameId = requestAnimationFrame(animate);
    }
}


// Pause and resume

function togglePlay() {

    playing = !playing;
    last = 0;

    if (!playing && frameId) {

        cancelAnimationFrame(frameId);
        frameId = 0;
    }

    updateInfo();

    startAnimation();
}


// Click individual stations

function selectStage(index) {

    current = index;
    elapsed = 0;
    playing = false;

    if (frameId) {

        cancelAnimationFrame(frameId);
        frameId = 0;
    }

    updateInfo();
    paint();
}


// Restart the complete cycle

function restart() {

    current = 0;
    elapsed = 0;
    cycles = 0;
    gasTime = 0;
    last = 0;

    updateInfo();
    paint();
}


// Avoid running animation in hidden tabs

document.addEventListener(
    "visibilitychange",
    () => {

        last = 0;

        startAnimation();
    }
);


// Initialize the laboratory

updateInfo();

paint();

startAnimation();

</script>

</body>
</html>
"""