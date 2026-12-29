const form = document.querySelector("#prediction-form");
const picker = form.elements.image;
const preview = document.querySelector("#preview");
const processing = document.querySelector("#processing");
const statusText = processing.querySelector("[role=status]");
const errorText = document.querySelector("#process-error");
const button = document.querySelector("#submit-button");
const stages = ["Mengirim foto…", "Membaca foto…", "Melakukan preprocessing…",
    "Mengklasifikasikan dengan CNN…", "Membuat Grad-CAM…", "Menyiapkan hasil…"];
let previewURL;

picker.addEventListener("change", () => {
    const file = picker.files[0];
    if (previewURL) URL.revokeObjectURL(previewURL);
    preview.hidden = !file;
    errorText.textContent = "";
    if (file) {
        previewURL = URL.createObjectURL(file);
        preview.querySelector("img").src = previewURL;
        preview.querySelector("figcaption").textContent = file.name;
    }
});

form.addEventListener("submit", async event => {
    event.preventDefault();
    if (button.disabled) return;
    const data = new FormData(form);
    const token = Array.from(crypto.getRandomValues(new Uint8Array(16)),
        n => n.toString(16).padStart(2, "0")).join("");
    let active = true;
    let timer;
    button.disabled = picker.disabled = true;
    processing.hidden = false;
    statusText.textContent = stages[0];
    errorText.textContent = "";
    async function poll() {
        try {
            const response = await fetch(new URL("proses/" + token, form.action), {cache: "no-store"});
            const {stage} = await response.json();
            if (active && stages[stage]) statusText.textContent = stages[stage];
        } catch {
            // The classification POST remains authoritative if a status read fails.
        }
        if (active) timer = setTimeout(poll, 180);
    }
    try {
        const pending = fetch(form.action, {method: "POST", body: data, headers: {"X-Process-ID": token}});
        poll();
        const response = await pending;
        if (!response.ok) {
            const page = new DOMParser().parseFromString(await response.text(), "text/html");
            throw new Error(page.querySelector("[role=alert]")?.textContent || "Klasifikasi gagal.");
        }
        const result = await response.json();
        window.location.assign(result.url);
    } catch (error) {
        errorText.textContent = error instanceof TypeError ? "Koneksi terputus. Kirim ulang foto." : error.message;
        button.disabled = picker.disabled = false;
        processing.hidden = true;
    } finally {
        active = false;
        clearTimeout(timer);
    }
});
