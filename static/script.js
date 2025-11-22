// Frontend logic for upload + prediction display

const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("preview");
const previewEmpty = document.getElementById("previewEmpty");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");

if (fileInput) {
  fileInput.addEventListener("change", handleFileChange);
}

function handleFileChange(e) {
  const file = e.target.files[0];
  if (!file) return;

  // local preview 
  const reader = new FileReader();
  reader.onload = (ev) => {
    if (previewImg) {
      previewImg.src = ev.target.result;
      previewImg.style.display = "block";
    }
    if (previewEmpty) {
      previewEmpty.style.display = "none";
    }
  };
  reader.readAsDataURL(file);

  //end to Flask backend
  const formData = new FormData();
  formData.append("file", file);

  if (statusEl) {
    statusEl.textContent = "Uploading image and running model…";
  }
  if (resultEl) {
    resultEl.innerHTML =
      '<p class="preview-empty">Running prediction on the server…</p>';
  }

  fetch("/predict", {
    method: "POST",
    body: formData,
  })
    .then((res) => res.json())
    .then((data) => {
      if (!data.success) {
        if (statusEl) {
          statusEl.textContent =
            "Error: " + (data.error || "Prediction failed.");
        }
        if (resultEl) {
          resultEl.innerHTML =
            '<p class="preview-empty">Prediction failed. Try another image.</p>';
        }
        return;
      }

      const confPct = (data.confidence * 100).toFixed(2);

      let top3Html = "";
      if (data.top3 && data.top3.length > 0) {
        top3Html =
          "<ol>" +
          data.top3
            .map(
              (item) =>
                `<li>${item.label} — ${(item.prob * 100).toFixed(2)}%</li>`
            )
            .join("") +
          "</ol>";
      }

      if (resultEl) {
        resultEl.innerHTML = `
          <h3>${data.label}</h3>
          <p>Confidence: ${confPct}%</p>
          <p><strong>Top 3 classes:</strong></p>
          ${top3Html}
          <div class="care-card">
            <strong>Care &amp; prevention:</strong><br>
            ${data.care}
          </div>
        `;
      }

      if (statusEl) {
        statusEl.textContent = "Prediction complete.";
      }
    })
    .catch((err) => {
      console.error(err);
      if (statusEl) {
        statusEl.textContent = "Error contacting server.";
      }
      if (resultEl) {
        resultEl.innerHTML =
          '<p class="preview-empty">Prediction failed due to a network error.</p>';
      }
    });
}