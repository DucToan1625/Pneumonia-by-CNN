
const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const selectBtn = document.getElementById("selectBtn");
const removeBtn = document.getElementById("removeBtn");

const placeholder = document.getElementById("placeholder");
const previewContainer = document.getElementById("previewContainer");
const previewImage = document.getElementById("previewImage");
const imageInfo = document.getElementById("imageInfo");

const analyzeBtn = document.getElementById("analyzeBtn");
const errorMessage = document.getElementById("errorMessage");

const emptyResult = document.getElementById("emptyResult");
const resultContent = document.getElementById("resultContent");

const predictionBox = document.getElementById("predictionBox");
const predictionLabel = document.getElementById("predictionLabel");
const predictionDescription = document.getElementById("predictionDescription");

const normalValue = document.getElementById("normalValue");
const pneumoniaValue = document.getElementById("pneumoniaValue");

const normalBar = document.getElementById("normalBar");
const pneumoniaBar = document.getElementById("pneumoniaBar");

const deviceValue = document.getElementById("deviceValue");

let selectedFile = null;
let previewURL = null;


// ============================================================
// 1. SELECT IMAGE
// ============================================================

selectBtn.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", (event) => {
    const file = event.target.files[0];

    if (file) {
        handleImage(file);
    }
});


// ============================================================
// 2. HANDLE IMAGE
// ============================================================

function handleImage(file) {

    errorMessage.textContent = "";

    const allowedTypes = [
        "image/jpeg",
        "image/png"
    ];

    if (!allowedTypes.includes(file.type)) {
        showError("Chỉ chấp nhận ảnh JPG, JPEG hoặc PNG.");
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showError("Dung lượng ảnh không được vượt quá 10 MB.");
        return;
    }

    selectedFile = file;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = URL.createObjectURL(file);

    previewImage.src = previewURL;

    placeholder.style.display = "none";
    previewContainer.style.display = "grid";

    imageInfo.textContent =
        `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;

    analyzeBtn.disabled = false;

    resetResult();
}


// ============================================================
// 3. REMOVE IMAGE
// ============================================================

removeBtn.addEventListener("click", () => {

    selectedFile = null;

    imageInput.value = "";

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    previewImage.removeAttribute("src");

    previewContainer.style.display = "none";
    placeholder.style.display = "block";

    imageInfo.textContent = "Chưa có hình ảnh được chọn";

    analyzeBtn.disabled = true;

    errorMessage.textContent = "";

    resetResult();
});


// ============================================================
// 4. DRAG AND DROP
// ============================================================

uploadArea.addEventListener("dragover", (event) => {
    event.preventDefault();
    uploadArea.classList.add("dragover");
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("dragover");
});

uploadArea.addEventListener("drop", (event) => {

    event.preventDefault();

    uploadArea.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    if (file) {
        handleImage(file);
    }
});


// ============================================================
// 5. SEND IMAGE TO FLASK API
// ============================================================

analyzeBtn.addEventListener("click", async () => {

    if (!selectedFile) {
        showError("Vui lòng chọn ảnh trước khi phân tích.");
        return;
    }

    const formData = new FormData();

    formData.append("image", selectedFile);

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Đang phân tích...";

    errorMessage.textContent = "";

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Không thể phân tích ảnh.");
        }

        displayResult(data);

    } catch (error) {

        showError(error.message);

    } finally {

        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = "<span>✦</span> Phân tích bằng CNN";

    }

});


// ============================================================
// 6. DISPLAY PREDICTION RESULT
// ============================================================

function displayResult(data) {

    emptyResult.style.display = "none";
    resultContent.style.display = "block";

    predictionLabel.textContent = data.predicted_class;

    if (data.predicted_class === "NORMAL") {

        predictionBox.classList.remove("pneumonia");

        predictionDescription.textContent =
            "Mô hình phân loại ảnh đầu vào thuộc lớp NORMAL.";

    } else {

        predictionBox.classList.add("pneumonia");

        predictionDescription.textContent =
            "Mô hình phân loại ảnh đầu vào thuộc lớp PNEUMONIA.";

    }

    const normalPercent = data.p_normal * 100;
    const pneumoniaPercent = data.p_pneumonia * 100;

    normalValue.textContent =
        normalPercent.toFixed(2) + "%";

    pneumoniaValue.textContent =
        pneumoniaPercent.toFixed(2) + "%";

    normalBar.style.width =
        normalPercent + "%";

    pneumoniaBar.style.width =
        pneumoniaPercent + "%";

    deviceValue.textContent = data.device.toUpperCase();
}


// ============================================================
// 7. RESET RESULT
// ============================================================

function resetResult() {

    resultContent.style.display = "none";
    emptyResult.style.display = "flex";

    predictionLabel.textContent = "";
    predictionDescription.textContent = "";

    normalValue.textContent = "0%";
    pneumoniaValue.textContent = "0%";

    normalBar.style.width = "0%";
    pneumoniaBar.style.width = "0%";

    predictionBox.classList.remove("pneumonia");
}


// ============================================================
// 8. ERROR MESSAGE
// ============================================================

function showError(message) {
    errorMessage.textContent = message;
}
