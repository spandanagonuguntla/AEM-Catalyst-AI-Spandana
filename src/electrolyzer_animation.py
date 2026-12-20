from pathlib import Path
import json
from src.cell_model import compare_cell_configurations
from src.catalyst_effect import compare_catalysts
from src.her_simulator import compare_her_catalysts

def create_animated_cell():

    html = """
<!DOCTYPE html>
<html>
<head>

<style>
body {
    margin: 0;
    font-family: 'Segoe UI', sans-serif;
    background: #F7FAFC;
    color: #234E4A;
}

.panel {
    padding: 18px;
    border-radius: 20px;
    background: white;
    text-align: center;
}

canvas {
    width: 100%;
    max-width: 800px;
}

button {
    background: #DDF3E8;
    border: 1px solid #9CCDBD;
    padding: 10px 20px;
    border-radius: 10px;
    cursor: pointer;
}
</style>

</head>

<body>

<div class="panel">

    <div style="
    display:grid;
    grid-template-columns:repeat(2, minmax(0, 1fr));
    gap:15px;
    margin:20px 0;
    text-align:left;
">

    <!-- HER Performance -->

    <div style="
        background:#E0F3E9;
        border-radius:18px;
        padding:20px;
    ">

        <h3>Cathode — HER</h3>

        <label for="herSelect">
            HER Catalyst
        </label>

        <select id="herSelect"
            style="width:100%; padding:10px;">
        </select>

        <p>HER Overpotential</p>

        <h2 id="herEta"
            style="color:#286A5E;">
        </h2>

        <p>Tafel Slope</p>
        <h3 id="herTafel"></h3>

        <p>Degradation Rate</p>
        <h3 id="herDegradation"></h3>

        <small id="herEffect"></small>

    </div>

    <!-- OER Performance -->

    <div style="
        background:#FBE9DF;
        border-radius:18px;
        padding:20px;
    ">

        <h3>Anode — OER</h3>

        <label for="catalystSelect">
            OER Catalyst
        </label>

        <select id="catalystSelect"
            style="width:100%; padding:10px;">
        </select>

        <p>OER Overpotential</p>

        <h2 id="etaValue"
            style="color:#AC6B4E;">
        </h2>

        <p>Tafel Slope</p>
        <h3 id="tafelValue"></h3>

        <p>Degradation Rate</p>
        <h3 id="degradationValue"></h3>

        <small id="catalystEffect"></small>

    </div>

</div>

<p style="font-size:12px; color:#61736E;">
    All performance values originate from
    synthetic catalyst response models.
</p>
   <div style="
    background:linear-gradient(
        110deg, #E0F3E9, #E2F0FA, #EBE4F8
    );
    padding:22px;
    border-radius:18px;
    margin:20px 0;
">

    <h3>AEM Electrolyzer Performance</h3>

    <div style="
        display:grid;
        grid-template-columns:repeat(2, 1fr);
        gap:15px;
    ">

        <div>
            <small>Estimated Cell Voltage</small>
            <h2 id="cellVoltage"></h2>
        </div>

        <div>
            <small>Ideal Energy Consumption</small>
            <h2 id="energyConsumption"></h2>
        </div>

    </div>

    <h4>Voltage Loss Breakdown</h4>

    <div id="voltageBar" style="
        display:flex;
        height:18px;
        border-radius:10px;
        overflow:hidden;
    "></div>

    <div id="voltageDetails" style="
        font-size:13px;
        line-height:1.9;
        margin-top:12px;
    "></div>

    <p style="font-size:11px;">
        Illustrative reference-condition model.
        Assumes 100% Faradaic efficiency.
    </p>

</div>
     <canvas id="cell" width="800" height="400"></canvas>
<div style="
    display:grid;
    grid-template-columns:repeat(2, minmax(0, 1fr));
    gap:15px;
    margin:20px 0;
    text-align:left;
">

    <div style="
        background:#E0F3E9;
        border-radius:16px;
        padding:20px;
    ">

        <h3>Cathode — HER</h3>

        <p><b>Hydrogen Evolution Reaction</b></p>

        <p>2H₂O + 2e⁻ → H₂ + 2OH⁻</p>

        <p>
            <b>Catalyst role:</b>
            Facilitates water dissociation and
            hydrogen formation at active sites.
        </p>

        <p>
            <b>Ionomer role:</b>
            Provides hydroxide-conducting pathways.
        </p>

        <p><b>Product:</b> Hydrogen (H₂)</p>

        <small>
            Qualitative HER illustration.
            Independent HER performance is not
            yet simulated.
        </small>

    </div>

    <div style="
        background:#FBE9DF;
        border-radius:16px;
        padding:20px;
    ">

        <h3>Anode — OER</h3>

        <p><b>Oxygen Evolution Reaction</b></p>

        <p>4OH⁻ → O₂ + 2H₂O + 4e⁻</p>

        <p>
            <b>Catalyst role:</b>
            Facilitates hydroxide oxidation
            and oxygen formation.
        </p>

        <p>
            <b>Ionomer role:</b>
            Enables hydroxide transport to
            catalyst active sites.
        </p>

        <p><b>Product:</b> Oxygen (O₂)</p>

        <small>
            Ni–Fe–Co catalyst performance
            predicted using the synthetic simulator.
        </small>

    </div>

</div>
    <button onclick="toggleAnimation()">
        Pause / Resume
    </button>

</div>

<script>

const canvas = document.getElementById("cell");
const ctx = canvas.getContext("2d");

let time = 0;
let running = true;
let last = 0;


// Draw an isometric component

function block(x, y, w, h, color) {

    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);

    ctx.fillStyle = "#FFFFFF66";

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + 25, y - 25);
    ctx.lineTo(x + w + 25, y - 25);
    ctx.lineTo(x + w, y);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#345B5B33";

    ctx.beginPath();
    ctx.moveTo(x + w, y);
    ctx.lineTo(x + w + 25, y - 25);
    ctx.lineTo(x + w + 25, y + h - 25);
    ctx.lineTo(x + w, y + h);
    ctx.closePath();
    ctx.fill();
}


// Draw a molecular sphere

function sphere(x, y, radius, color) {

    const gradient = ctx.createRadialGradient(
        x - 3, y - 3, 1,
        x, y, radius
    );

    gradient.addColorStop(0, "#FFFFFF");
    gradient.addColorStop(1, color);

    ctx.fillStyle = gradient;

    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
}


// Draw labels

function label(text, x, y) {

    ctx.fillStyle = "#234E4A";
    ctx.font = "14px Segoe UI";
    ctx.textAlign = "center";

    ctx.fillText(text, x, y);
}


// Draw the electrolyzer
// Catalyst particles and ionomer network

function catalystLayer(x, colors, gasCount) {

    // Continuous ionomer pathway

    ctx.strokeStyle = "#9477D3";
    ctx.lineWidth = 3;

    ctx.beginPath();
    ctx.moveTo(x - 9, 150);

    for (let i = 0; i < 7; i++) {

        let offset = i % 2 === 0 ? 9 : -9;

        ctx.lineTo(
            x + offset,
            160 + i * 24
        );
    }

    ctx.stroke();

    // Catalyst particles

    for (let row = 0; row < 7; row++) {

        for (let col = 0; col < 2; col++) {

            let px = x - 8 + col * 16;
            let py = 158 + row * 24;

            let color = colors[
                (row * 2 + col) % colors.length
            ];

            sphere(px, py, 5.5, color);
        }
    }

    // Highlight a reaction site when gas emerges

    let phase = (time * 0.25 * gasCount) % 1;

    if (phase < 0.4) {

        ctx.beginPath();

        ctx.arc(
            x,
            230,
            8 + phase * 25,
            0,
            Math.PI * 2
        );

        ctx.strokeStyle = "rgba(242, 174, 76, 0.8)";
        ctx.lineWidth = 2;

        ctx.stroke();
    }
}
function draw() {

    ctx.clearRect(0, 0, 800, 400);

    // Cell components

    block(160, 140, 70, 180, "#DDEEF7");
    block(245, 140, 35, 180, "#9DDDC6");
    block(335, 140, 85, 180, "#C8B8ED");
    block(475, 140, 35, 180, "#F5BEA5");
    block(525, 140, 70, 180, "#E9D8D0");
// Cathode HER catalyst particles

catalystLayer(
    262,
    ["#399F87"],
    6
);

// Anode Ni-Fe-Co OER catalyst particles

catalystLayer(
    493,
    ["#62B99D", "#78A9D6", "#9C81D0"],
    3
);
    label("Cathode", 195, 345);
    label("HER", 262, 345);
    label("AEM", 377, 345);
    label("OER", 493, 345);
    label("Anode", 560, 345);

    // Continuous hydroxide transport

    for (let i = 0; i < 7; i++) {

        let progress = (time * 0.3 + i / 7) % 1;
        let x = 262 + progress * 231;

        sphere(x, 230, 7, "#9477D3");
    }

    label("OH⁻ →", 377, 210);

    // Hydrogen evolution

    for (let i = 0; i < 6; i++) {

        let progress = (time * 0.25 + i / 6) % 1;

        let y = 230 - progress * 180;
        let x = 250 - progress * 55;

        sphere(x, y, 7, "#69C9B0");
        sphere(x + 8, y, 7, "#69C9B0");
    }

    // Oxygen evolution

    for (let i = 0; i < 3; i++) {

        let progress = (time * 0.25 + i / 3) % 1;

        let y = 230 - progress * 180;
        let x = 490 + progress * 70;

        sphere(x, y, 8, "#EEA17F");
        sphere(x + 9, y, 8, "#EEA17F");
    }

    label("Hydrogen (H₂)", 195, 35);
    label("Oxygen (O₂)", 560, 35);
}


// Browser-side animation loop

function animate(now) {

    if (!running) return;

    if (!last) last = now;

    if (now - last >= 33) {

        time += Math.min((now - last) / 1000, 0.1);

        last = now;

        draw();
    }

    requestAnimationFrame(animate);
}


function toggleAnimation() {

    running = !running;

    last = 0;

    if (running) {

        requestAnimationFrame(animate);
    }
}


const catalystData = __CATALYSTS__;

const selector = document.getElementById(
    "catalystSelect"
);

catalystData.forEach((catalyst, index) => {

    const option = document.createElement("option");

    option.value = index;
    option.textContent = catalyst.catalyst;

    selector.appendChild(option);
});


function updateCatalyst() {

    const selected = catalystData[
        Number(selector.value)
    ];

    const reference = catalystData[0];

    document.getElementById(
        "etaValue"
    ).textContent =
        selected.overpotential_mV.toFixed(2) + " mV";

    document.getElementById(
        "tafelValue"
    ).textContent =
        selected.tafel_slope.toFixed(2) + " mV/dec";

    document.getElementById(
        "degradationValue"
    ).textContent =
        selected.degradation.toFixed(3) + " mV/h";

    const difference =
        selected.overpotential_mV -
        reference.overpotential_mV;

    const sign = difference > 0 ? "+" : "";

    document.getElementById(
        "catalystEffect"
    ).textContent =
        sign + difference.toFixed(2) +
        " mV OER overpotential relative to " +
        reference.catalyst;
}


selector.addEventListener(
    "change",
    updateCatalyst
);
const herData = __HER_CATALYSTS__;

const herSelector = document.getElementById(
    "herSelect"
);

herData.forEach((catalyst, index) => {

    const option = document.createElement(
        "option"
    );

    option.value = index;
    option.textContent = catalyst.catalyst;

    herSelector.appendChild(option);
});


function updateHER() {

    const selected = herData[
        Number(herSelector.value)
    ];

    const reference = herData[0];

    document.getElementById(
        "herEta"
    ).textContent =
        selected.overpotential_mV.toFixed(2)
        + " mV";

    document.getElementById(
        "herTafel"
    ).textContent =
        selected.tafel_slope.toFixed(2)
        + " mV/dec";

    document.getElementById(
        "herDegradation"
    ).textContent =
        selected.degradation.toFixed(3)
        + " mV/h";

    const difference =
        selected.overpotential_mV
        - reference.overpotential_mV;

    const sign = difference > 0 ? "+" : "";

    document.getElementById(
        "herEffect"
    ).textContent =
        sign + difference.toFixed(2)
        + " mV relative to "
        + reference.catalyst;
}


herSelector.addEventListener(
    "change",
    updateHER
);

updateHER();
updateCatalyst();
const cellData = __CELL_DATA__;


function updateCellPerformance() {

    const selectedHER = herData[
        Number(herSelector.value)
    ].catalyst;

    const selectedOER = catalystData[
        Number(selector.value)
    ].catalyst;

    const result = cellData.find(item =>
        item.HER_catalyst === selectedHER &&
        item.OER_catalyst === selectedOER
    );

    if (!result) return;

    document.getElementById(
        "cellVoltage"
    ).textContent =
        result.cell_voltage_V.toFixed(4)
        + " V";

    document.getElementById(
        "energyConsumption"
    ).textContent =
        result.energy_kWh_kg_H2.toFixed(2)
        + " kWh/kg H₂";

    const reversibleVoltage =
        result.cell_voltage_V
        - result.her_loss_V
        - result.oer_loss_V
        - result.ohmic_loss_V;

    const components = [

        {
            name: "Reversible voltage",
            value: reversibleVoltage,
            color: "#A8CFF0"
        },

        {
            name: "HER overpotential",
            value: result.her_loss_V,
            color: "#9DDDC6"
        },

        {
            name: "OER overpotential",
            value: result.oer_loss_V,
            color: "#F5BEA5"
        },

        {
            name: "Ohmic loss",
            value: result.ohmic_loss_V,
            color: "#C8B8ED"
        }
    ];

    const bar = document.getElementById(
        "voltageBar"
    );

    bar.replaceChildren();

    const details = document.getElementById(
        "voltageDetails"
    );

    details.replaceChildren();

    components.forEach(component => {

        const segment = document.createElement(
            "div"
        );

        segment.style.background = component.color;

        segment.style.width =
            (component.value /
            result.cell_voltage_V * 100) + "%";

        bar.appendChild(segment);

        const row = document.createElement("div");

        row.textContent =
            component.name + ": "
            + component.value.toFixed(4)
            + " V";

        details.appendChild(row);
    });
}


herSelector.addEventListener(
    "change",
    updateCellPerformance
);

selector.addEventListener(
    "change",
    updateCellPerformance
);

updateCellPerformance();
draw();

requestAnimationFrame(animate);

</script>

</body>
</html>
"""
    html = html.replace(
        "__CATALYSTS__",
        json.dumps(compare_catalysts()),
    )

    html = html.replace(
        "__HER_CATALYSTS__",
        json.dumps(compare_her_catalysts()),
    )
    html = html.replace(
        "__CELL_DATA__",
        json.dumps(
            compare_cell_configurations()
        ),
    )
    return html

if __name__ == "__main__":

    Path("electrolyzer_preview.html").write_text(
        create_animated_cell(),
        encoding="utf-8",
    )

    print("Electrolyzer preview created successfully.")