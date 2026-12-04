/**
 * Realtime JavaScript Client for Smart Parking Web Dashboard (Raspberry Pi 5)
 * Polling interval: 500ms
 */

let PARKING_FEE_PER_HOUR = 4000;
let userCamStream = null;

function formatVnd(amount) {
    const val = Math.round(Number(amount) || 0);
    return `${val.toLocaleString("vi-VN")} VND`;
}

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

document.addEventListener("DOMContentLoaded", () => {
    // Start WebRTC ultra-low latency streams
    initWebRTCStream("tracking", "video-tracking", "stream-tracking", "tag-proto-tracking");
    initWebRTCStream("gate", "video-gate", "stream-gate", "tag-proto-gate");

    // Initialize Fee Calculator & Web Face Scan file input
    initFeeCalculator();
    initUserFaceUpload();

    // Start initial polling loops
    fetchSystemInfo();
    fetchParkingInfo();
    fetchStatusInfo();
    fetchRecentSessions();

    setInterval(fetchSystemInfo, 1000);
    setInterval(fetchParkingInfo, 500);
    setInterval(fetchStatusInfo, 500);
    setInterval(fetchRecentSessions, 3000);
});

async function fetchSystemInfo() {
    try {
        const res = await fetch("/api/system");
        if (!res.ok) return;
        const data = await res.json();

        document.getElementById("val-fps").innerText = data.fps || "0";
        document.getElementById("val-cpu").innerText = `${data.cpu_percent}%`;
        document.getElementById("val-ram").innerText = `${data.ram_percent}%`;
        
        if (data.cpu_temp !== null && data.cpu_temp !== undefined) {
            document.getElementById("val-temp").innerText = `${data.cpu_temp} °C`;
        } else {
            document.getElementById("val-temp").innerText = "N/A";
        }

        // Camera indicators
        const indTrack = document.getElementById("ind-cam-track");
        const indGate = document.getElementById("ind-cam-gate");

        if (data.camera_status.tracking_camera === "ONLINE") {
            indTrack.querySelector(".dot").style.backgroundColor = "var(--accent-green)";
        } else {
            indTrack.querySelector(".dot").style.backgroundColor = "var(--accent-red)";
        }

        if (data.camera_status.gate_camera === "ONLINE") {
            indGate.querySelector(".dot").style.backgroundColor = "var(--accent-green)";
        } else {
            indGate.querySelector(".dot").style.backgroundColor = "var(--accent-red)";
        }
    } catch (err) {
        console.warn("System telemetry fetch error:", err);
    }
}

async function fetchParkingInfo() {
    try {
        const res = await fetch("/api/parking");
        if (!res.ok) return;
        const data = await res.json();

        document.getElementById("sum-occupied").innerText = data.total_occupied || 0;
        document.getElementById("sum-vacant").innerText = data.total_vacant || 0;
        document.getElementById("sum-pending").innerText = data.pending_count || 0;

        // Render 12 slot cards
        if (data.slots) {
            Object.keys(data.slots).forEach(slotId => {
                const slotData = data.slots[slotId];
                const cardEl = document.getElementById(`slot-${slotId}`);
                if (!cardEl) return;

                const statusEl = cardEl.querySelector(".slot-status");
                const infoEl = cardEl.querySelector(".slot-info");

                if (slotData.occupied) {
                    cardEl.classList.remove("vacant");
                    cardEl.classList.add("occupied");
                    statusEl.innerText = "ĐANG ĐỖ";
                    
                    let infoTxt = `Xe #${slotData.vehicle_id || '?'}`;
                    infoEl.innerText = infoTxt;
                } else {
                    cardEl.classList.remove("occupied");
                    cardEl.classList.add("vacant");
                    statusEl.innerText = "TRỐNG";
                    infoEl.innerText = "--";
                }
            });
        }
    } catch (err) {
        console.warn("Parking occupancy fetch error:", err);
    }
}

async function fetchStatusInfo() {
    try {
        const res = await fetch("/api/status");
        if (!res.ok) return;
        const data = await res.json();

        // System status banner
        const bannerEl = document.getElementById("system-status-banner");
        bannerEl.querySelector(".banner-title").innerText = data.status_msg || "SẴN SÀNG";
        bannerEl.querySelector(".banner-sub").innerText = data.last_transaction || "Chưa có giao dịch";
        bannerEl.style.borderLeftColor = data.status_color_hex || "var(--accent-blue)";

        // Barrier status update
        const barrierPill = document.getElementById("barrier-status-pill");
        if (barrierPill) {
            barrierPill.innerText = data.barrier_status || "BARRIER: CLOSED";
            if (data.barrier_status && data.barrier_status.includes("OPEN")) {
                barrierPill.classList.add("open");
            } else {
                barrierPill.classList.remove("open");
            }
        }

        // Dual Hardware Barrier pills (Entry & Exit)
        const entryPill = document.getElementById("entry-barrier-pill");
        if (entryPill) {
            const entryState = data.entry_barrier || "CLOSED";
            entryPill.innerText = `CỔNG VÀO (GPIO 5): ${entryState}`;
            if (entryState === "OPEN") {
                entryPill.classList.add("open");
            } else {
                entryPill.classList.remove("open");
            }
        }

        const exitPill = document.getElementById("exit-barrier-pill");
        if (exitPill) {
            const exitState = data.exit_barrier || "CLOSED";
            exitPill.innerText = `CỔNG RA (GPIO 6): ${exitState}`;
            if (exitState === "OPEN") {
                exitPill.classList.add("open");
            } else {
                exitPill.classList.remove("open");
            }
        }
    } catch (err) {
        console.warn("Status fetch error:", err);
    }
}

async function fetchRecentSessions() {
    try {
        const res = await fetch("/api/sessions");
        if (!res.ok) return;
        const data = await res.json();

        if (data.rate_per_hour) {
            PARKING_FEE_PER_HOUR = Number(data.rate_per_hour) || 4000;
        }

        const tbody = document.getElementById("sessions-table-body");
        if (!data.recent_sessions || data.recent_sessions.length === 0) {
            tbody.innerHTML = `<tr><td colspan="8" class="empty-msg">Chưa có thông tin phiên đỗ xe...</td></tr>`;
            return;
        }

        let html = "";
        data.recent_sessions.forEach(sess => {
            const isActive = sess.active == 1;
            const statusBadge = isActive
                ? `<span class="badge-active text-success">● DANG DO</span>`
                : `<span class="badge-closed text-secondary">✓ DA RA</span>`;

            const durMin = isActive
                ? (sess.current_duration_minutes ?? sess.duration_minutes)
                : sess.duration_minutes;
            const durText = (durMin !== null && durMin !== undefined)
                ? `${Number(durMin).toFixed(1)} phút`
                : "--";

            let feeVal = sess.fee_vnd;
            if ((feeVal === null || feeVal === undefined) && durMin !== null && durMin !== undefined) {
                feeVal = Math.round((Number(durMin) / 60.0) * PARKING_FEE_PER_HOUR);
            }
            const feeText = (feeVal !== null && feeVal !== undefined)
                ? `${formatVnd(feeVal)}${isActive ? ' <small class="text-secondary">(tạm tính)</small>' : ''}`
                : "--";

            html += `
                <tr>
                    <td>#${sess.id}</td>
                    <td><strong class="text-accent">${escapeHtml(sess.plate)}</strong></td>
                    <td>${escapeHtml(sess.person_name || 'Guest')}</td>
                    <td>${escapeHtml(sess.time_in || '--')}</td>
                    <td>${escapeHtml(sess.time_out || '--')}</td>
                    <td>${durText}</td>
                    <td><strong class="text-warning">${feeText}</strong></td>
                    <td>${statusBadge}</td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    } catch (err) {
        console.warn("Sessions history fetch error:", err);
    }
}

async function triggerAction(actionName) {
    try {
        const res = await fetch(`/api/action/${actionName}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" }
        });
        const data = await res.json();
        if (data.success) {
            console.log(`Action '${actionName}' triggered successfully.`);
        } else {
            alert(`Lỗi kích hoạt hành động: ${data.error}`);
        }
    } catch (err) {
        alert(`Không thể kết nối đến máy chủ: ${err}`);
    }
}

// -------------------------------------------------------------
// WebRTC Stream Management (Ultra-Low Latency UDP with MJPEG Fallback)
// -------------------------------------------------------------
const peerConnections = {};

async function initWebRTCStream(streamName, videoId, imgId, badgeId) {
    const videoEl = document.getElementById(videoId);
    const imgEl = document.getElementById(imgId);
    const badgeEl = document.getElementById(badgeId);

    function fallbackToMJPEG(reason) {
        console.warn(`[WebRTC] Falling back to MJPEG for ${streamName}: ${reason}`);
        if (badgeEl) {
            badgeEl.innerText = "MJPEG TCP";
            badgeEl.classList.add("mjpeg");
        }
        if (videoEl) videoEl.style.display = "none";
        if (imgEl) {
            imgEl.style.display = "block";
            imgEl.src = `/video_feed/${streamName}?t=` + Date.now();
        }
    }

    if (!window.RTCPeerConnection) {
        fallbackToMJPEG("Browser lacks RTCPeerConnection support");
        return;
    }

    try {
        if (peerConnections[streamName]) {
            try { peerConnections[streamName].close(); } catch (e) {}
            delete peerConnections[streamName];
        }

        const pc = new RTCPeerConnection({
            iceServers: [
                { urls: "stun:stun.l.google.com:19302" }
            ]
        });
        peerConnections[streamName] = pc;

        // Indicate that client only wants to receive video
        pc.addTransceiver("video", { direction: "recvonly" });

        pc.ontrack = (event) => {
            if (event.track.kind === "video") {
                const stream = event.streams && event.streams[0] ? event.streams[0] : new MediaStream([event.track]);
                videoEl.srcObject = stream;
                videoEl.style.display = "block";
                if (imgEl) imgEl.style.display = "none";
                if (badgeEl) {
                    badgeEl.innerText = "WebRTC UDP";
                    badgeEl.classList.remove("mjpeg");
                }
                videoEl.play().catch(e => console.log("Video auto-play policy suppressed:", e));
            }
        };

        pc.oniceconnectionstatechange = () => {
            if (pc.iceConnectionState === "failed") {
                fallbackToMJPEG("ICE connection state: failed");
            }
        };

        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);

        // Wait for ICE gathering to collect local host candidates
        await new Promise((resolve) => {
            if (pc.iceGatheringState === "complete") {
                resolve();
            } else {
                const checkState = () => {
                    if (pc.iceGatheringState === "complete") {
                        pc.removeEventListener("icegatheringstatechange", checkState);
                        resolve();
                    }
                };
                pc.addEventListener("icegatheringstatechange", checkState);
                setTimeout(resolve, 800); // 800ms safety timeout
            }
        });

        const res = await fetch(`/webrtc/offer?stream=${streamName}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                sdp: pc.localDescription.sdp,
                type: pc.localDescription.type,
                stream: streamName
            })
        });

        if (!res.ok) {
            throw new Error(`Signaling error (HTTP ${res.status})`);
        }

        const answer = await res.json();
        if (answer.error) {
            throw new Error(answer.error);
        }

        await pc.setRemoteDescription(new RTCSessionDescription(answer));

    } catch (err) {
        fallbackToMJPEG(err.message || err);
    }
}

// Cleanly close WebRTC & local user camera sessions when leaving the dashboard tab
window.addEventListener("beforeunload", () => {
    stopUserCamera();
    Object.values(peerConnections).forEach(pc => {
        try { pc.close(); } catch (e) {}
    });
});

// -------------------------------------------------------------
// Web User Camera Face Scan to Find Car
// -------------------------------------------------------------
function initUserFaceUpload() {
    const handleImageFile = async (file) => {
        if (!file || !file.type.startsWith("image/")) {
            renderFindCarMessage("err", "Tệp không hợp lệ", "Vui lòng chọn tệp hình ảnh (JPG, PNG, WEBP...).");
            return;
        }

        const previewEl = document.getElementById("user-cam-preview");
        const videoEl = document.getElementById("user-cam-video");
        const placeholderEl = document.getElementById("user-cam-placeholder");

        try {
            const resizedDataUrl = await resizeImageFileToDataUrl(file, 800);
            if (previewEl) {
                previewEl.src = resizedDataUrl;
                previewEl.style.display = "block";
                if (videoEl) videoEl.style.display = "none";
                if (placeholderEl) placeholderEl.style.display = "none";
            }
            await submitFaceSearch({ image: resizedDataUrl }, false);
        } catch (err) {
            // Fallback to raw FormData upload if browser fails canvas decoding (e.g. HEIC)
            const formData = new FormData();
            formData.append("image", file);
            await submitFaceSearch(formData, true);
        }
    };

    ["user-face-camera-input", "user-face-file-input"].forEach(inputId => {
        const inputEl = document.getElementById(inputId);
        if (!inputEl) return;
        inputEl.addEventListener("change", async (event) => {
            const file = event.target.files && event.target.files[0];
            if (file) {
                await handleImageFile(file);
            }
            inputEl.value = "";
        });
    });

    // Drag & Drop support on viewport (PC)
    const dropzone = document.getElementById("user-cam-dropzone");
    if (dropzone) {
        ["dragenter", "dragover"].forEach(evtName => {
            dropzone.addEventListener(evtName, (e) => {
                e.preventDefault();
                dropzone.classList.add("drag-over");
            });
        });
        ["dragleave", "drop"].forEach(evtName => {
            dropzone.addEventListener(evtName, (e) => {
                e.preventDefault();
                dropzone.classList.remove("drag-over");
            });
        });
        dropzone.addEventListener("drop", async (e) => {
            const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
            if (file) await handleImageFile(file);
        });
    }

    // Paste image support (Ctrl+V on PC)
    document.addEventListener("paste", async (e) => {
        const items = e.clipboardData && e.clipboardData.items;
        if (!items) return;
        for (const item of items) {
            if (item.type && item.type.startsWith("image/")) {
                const file = item.getAsFile();
                if (file) {
                    await handleImageFile(file);
                    break;
                }
            }
        }
    });

    // Proactive hint when running over plain HTTP (non-localhost)
    const hintText = document.getElementById("user-cam-hint-text");
    const pillEl = document.getElementById("user-cam-pill");
    if (!window.isSecureContext && hintText) {
        hintText.innerHTML =
            "Đang truy cập qua <strong>HTTP</strong> nên trình duyệt khóa camera trực tiếp. " +
            "Trên điện thoại hãy bấm <strong>🤳 Chụp Camera ĐT</strong>; trên PC hãy bấm <strong>🖼️ Chọn / Kéo Thả / Dán Ảnh</strong> " +
            "hoặc chạy server với cờ <code>--https</code>.";
        if (pillEl) pillEl.innerText = "HTTP (DÙNG CHỤP / TẢI ẢNH)";
    }
}

function resizeImageFileToDataUrl(file, maxDim = 800) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error("File read error"));
        reader.onload = () => {
            const img = new Image();
            img.onerror = () => reject(new Error("Image decode error"));
            img.onload = () => {
                let w = img.naturalWidth || img.width;
                let h = img.naturalHeight || img.height;
                if (Math.max(w, h) > maxDim) {
                    const scale = maxDim / Math.max(w, h);
                    w = Math.round(w * scale);
                    h = Math.round(h * scale);
                }
                const canvas = document.createElement("canvas");
                canvas.width = w;
                canvas.height = h;
                const ctx = canvas.getContext("2d");
                ctx.drawImage(img, 0, 0, w, h);
                resolve(canvas.toDataURL("image/jpeg", 0.90));
            };
            img.src = reader.result;
        };
        reader.readAsDataURL(file);
    });
}

async function startUserCamera() {
    const videoEl = document.getElementById("user-cam-video");
    const previewEl = document.getElementById("user-cam-preview");
    const placeholderEl = document.getElementById("user-cam-placeholder");
    const pillEl = document.getElementById("user-cam-pill");
    const btnCapture = document.getElementById("btn-capture-find-car");
    const btnStop = document.getElementById("btn-stop-user-cam");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        renderFindCarMessage(
            "warn",
            "Trình duyệt khóa Camera trực tiếp do kết nối HTTP",
            "Trình duyệt trên cả PC và Điện thoại chỉ cho phép mở webcam trực tiếp qua HTTPS hoặc localhost. " +
            "Cách khác không cần HTTPS: trên điện thoại bấm \"🤳 Chụp Camera ĐT\" (mở thẳng app Camera); trên PC bấm \"🖼️ Chọn / Kéo Thả / Dán Ảnh\"; hoặc chạy lại server với tham số \"--https\"."
        );
        return;
    }

    try {
        stopUserCamera();
        userCamStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
            audio: false,
        });

        videoEl.srcObject = userCamStream;
        videoEl.style.display = "block";
        if (previewEl) previewEl.style.display = "none";
        if (placeholderEl) placeholderEl.style.display = "none";
        if (pillEl) {
            pillEl.innerText = "CAMERA ĐANG BẬT";
            pillEl.classList.add("active");
        }
        if (btnCapture) btnCapture.disabled = false;
        if (btnStop) btnStop.disabled = false;
    } catch (err) {
        renderFindCarMessage(
            "err",
            "Không thể mở camera thiết bị",
            `Lỗi: ${err.message || err}. Bạn có thể dùng nút "📁 Chụp / Tải Ảnh" để tải ảnh khuôn mặt lên.`
        );
    }
}

function stopUserCamera() {
    if (userCamStream) {
        userCamStream.getTracks().forEach(track => track.stop());
        userCamStream = null;
    }

    const videoEl = document.getElementById("user-cam-video");
    const previewEl = document.getElementById("user-cam-preview");
    const placeholderEl = document.getElementById("user-cam-placeholder");
    const pillEl = document.getElementById("user-cam-pill");
    const btnCapture = document.getElementById("btn-capture-find-car");
    const btnStop = document.getElementById("btn-stop-user-cam");

    if (videoEl) {
        videoEl.srcObject = null;
        videoEl.style.display = "none";
    }
    if (placeholderEl && (!previewEl || previewEl.style.display === "none")) {
        placeholderEl.style.display = "block";
    }
    if (pillEl) {
        pillEl.innerText = "CAMERA CHƯA BẬT";
        pillEl.classList.remove("active");
    }
    if (btnCapture) btnCapture.disabled = true;
    if (btnStop) btnStop.disabled = true;
}

async function captureAndFindCar() {
    const videoEl = document.getElementById("user-cam-video");
    const canvasEl = document.getElementById("user-cam-canvas");
    const previewEl = document.getElementById("user-cam-preview");

    if (!userCamStream || !videoEl || videoEl.videoWidth === 0) {
        renderFindCarMessage("warn", "Camera chưa sẵn sàng", "Vui lòng đợi hình ảnh camera hiển thị rồi thử lại.");
        return;
    }

    canvasEl.width = videoEl.videoWidth;
    canvasEl.height = videoEl.videoHeight;
    const ctx = canvasEl.getContext("2d");
    ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);

    const dataUrl = canvasEl.toDataURL("image/jpeg", 0.92);
    if (previewEl) {
        previewEl.src = dataUrl;
    }

    await submitFaceSearch({ image: dataUrl }, false);
}

async function submitFaceSearch(payload, isFormData) {
    const resultPanel = document.getElementById("web-find-car-result");
    if (resultPanel) {
        resultPanel.innerHTML = `
            <div class="result-empty-state">
                <div class="result-empty-icon">⏳</div>
                <h3>Đang phân tích khuôn mặt...</h3>
                <p>Hệ thống đang trích xuất đặc trưng khuôn mặt và tìm xe của bạn trong bãi.</p>
            </div>
        `;
    }

    clearSlotHighlights();

    try {
        const fetchOptions = isFormData
            ? { method: "POST", body: payload }
            : {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            };

        const res = await fetch("/api/find_car_by_face", fetchOptions);
        const data = await res.json();

        if (!data.success) {
            renderFindCarMessage("err", "Quét mặt không thành công", data.error || "Vui lòng thử lại.");
            return;
        }

        if (!data.found) {
            const simPct = data.similarity ? `${(data.similarity * 100).toFixed(1)}%` : "0%";
            renderFindCarMessage(
                "warn",
                "Không tìm thấy xe khớp khuôn mặt",
                `${data.message || "Không tìm thấy phiên đỗ xe đang hoạt động."} (Độ khớp cao nhất: ${simPct})`
            );
            return;
        }

        // Highlight matched slot on Parking Map
        if (data.slot_id) {
            const slotEl = document.getElementById(`slot-${data.slot_id}`);
            if (slotEl) {
                slotEl.classList.add("slot-highlight");
            }
        }

        // Sync Fee Calculator with found vehicle
        const plateInput = document.getElementById("fee-plate-input");
        if (plateInput && data.plate) {
            plateInput.value = data.plate;
        }
        updateFeeResultUI({
            label: `Phí tạm tính xe ${data.plate} (Phiên #${data.session_id})`,
            hours: data.duration_hours,
            minutes: data.duration_minutes,
            feeVnd: data.fee_vnd,
            rate: data.rate_per_hour,
        });

        const simPct = (Number(data.similarity || 0) * 100).toFixed(1);
        const hoursDisplay = Number(data.duration_hours || 0).toFixed(2);
        resultPanel.innerHTML = `
            <div class="find-result-card">
                <div class="find-result-header">
                    <strong>✅ ĐÃ TÌM THẤY XE CỦA BẠN</strong>
                    <span class="find-result-badge ok">Khớp ${simPct}%</span>
                </div>
                <div class="find-result-grid">
                    <div class="find-result-item">
                        <span class="lbl">Biển số xe</span>
                        <span class="val text-accent">${escapeHtml(data.plate)}</span>
                    </div>
                    <div class="find-result-item highlight-slot">
                        <span class="lbl">Vị trí đỗ</span>
                        <span class="val">${escapeHtml(data.slot_display)}</span>
                    </div>
                    <div class="find-result-item">
                        <span class="lbl">Phiên / Chủ xe</span>
                        <span class="val">#${data.session_id} • ${escapeHtml(data.person_name)}</span>
                    </div>
                    <div class="find-result-item">
                        <span class="lbl">Giờ vào bãi</span>
                        <span class="val">${escapeHtml(data.time_in)}</span>
                    </div>
                    <div class="find-result-item">
                        <span class="lbl">Thời gian đã gửi</span>
                        <span class="val">${Number(data.duration_minutes).toFixed(1)} phút (${hoursDisplay} giờ)</span>
                    </div>
                    <div class="find-result-item highlight-fee">
                        <span class="lbl">Phí tạm tính</span>
                        <span class="val">${formatVnd(data.fee_vnd)}</span>
                    </div>
                </div>
            </div>
        `;
    } catch (err) {
        renderFindCarMessage("err", "Lỗi kết nối máy chủ", `Không thể gửi ảnh nhận diện: ${err.message || err}`);
    }
}

function renderFindCarMessage(level, title, detail) {
    const resultPanel = document.getElementById("web-find-car-result");
    if (!resultPanel) return;

    const badgeText = level === "ok" ? "THÀNH CÔNG" : (level === "warn" ? "THÔNG BÁO" : "LỖI");
    resultPanel.innerHTML = `
        <div class="find-result-card">
            <div class="find-result-header">
                <strong>${escapeHtml(title)}</strong>
                <span class="find-result-badge ${level}">${badgeText}</span>
            </div>
            <p style="font-size: 0.84rem; color: var(--text-secondary); line-height: 1.5;">
                ${escapeHtml(detail)}
            </p>
        </div>
    `;
}

function clearSlotHighlights() {
    document.querySelectorAll(".slot-card.slot-highlight").forEach(el => {
        el.classList.remove("slot-highlight");
    });
}

// -------------------------------------------------------------
// Parking Fee Calculator (Formula: hours * 4000 VND)
// -------------------------------------------------------------
function initFeeCalculator() {
    const hoursInput = document.getElementById("fee-hours-input");
    const minutesInput = document.getElementById("fee-minutes-input");
    const plateInput = document.getElementById("fee-plate-input");

    if (!hoursInput || !minutesInput) return;

    hoursInput.addEventListener("input", () => {
        const hrs = Math.max(0, parseFloat(hoursInput.value) || 0);
        const mins = Math.round(hrs * 60);
        minutesInput.value = mins;
        const feeVnd = Math.round(hrs * PARKING_FEE_PER_HOUR);
        updateFeeResultUI({
            label: "Tạm tính theo số giờ nhập",
            hours: hrs,
            minutes: mins,
            feeVnd: feeVnd,
            rate: PARKING_FEE_PER_HOUR,
        });
    });

    minutesInput.addEventListener("input", () => {
        const mins = Math.max(0, parseFloat(minutesInput.value) || 0);
        const hrs = mins / 60.0;
        hoursInput.value = hrs.toFixed(2);
        const feeVnd = Math.round(hrs * PARKING_FEE_PER_HOUR);
        updateFeeResultUI({
            label: "Tạm tính theo số phút nhập",
            hours: hrs,
            minutes: mins,
            feeVnd: feeVnd,
            rate: PARKING_FEE_PER_HOUR,
        });
    });

    if (plateInput) {
        plateInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                lookupFeeByPlate();
            }
        });
    }
}

function updateFeeResultUI({ label, hours, minutes, feeVnd, rate }) {
    const labelEl = document.getElementById("fee-result-label");
    const detailEl = document.getElementById("fee-result-detail");
    const amountEl = document.getElementById("fee-result-amount");

    const usedRate = rate || PARKING_FEE_PER_HOUR;
    const hrsNum = Number(hours || 0);
    const minNum = Number(minutes || 0);

    if (labelEl) labelEl.innerText = label;
    if (detailEl) {
        detailEl.innerText = `${hrsNum.toFixed(2)} giờ (${minNum.toFixed(1)} phút) × ${formatVnd(usedRate)}`;
    }
    if (amountEl) {
        amountEl.innerText = formatVnd(feeVnd);
    }
}

async function lookupFeeByPlate() {
    const plateInput = document.getElementById("fee-plate-input");
    if (!plateInput) return;
    const plate = plateInput.value.trim();

    if (!plate) {
        updateFeeResultUI({
            label: "Vui lòng nhập biển số xe cần tra cứu",
            hours: 0,
            minutes: 0,
            feeVnd: 0,
            rate: PARKING_FEE_PER_HOUR,
        });
        return;
    }

    try {
        const res = await fetch(`/api/calculate_fee?plate=${encodeURIComponent(plate)}`);
        const data = await res.json();
        if (!data.success) {
            const labelEl = document.getElementById("fee-result-label");
            const detailEl = document.getElementById("fee-result-detail");
            const amountEl = document.getElementById("fee-result-amount");
            if (labelEl) labelEl.innerText = "Không tìm thấy xe";
            if (detailEl) detailEl.innerText = data.error || "Biển số không có trong bãi.";
            if (amountEl) amountEl.innerText = "--";
            return;
        }

        const hoursInput = document.getElementById("fee-hours-input");
        const minutesInput = document.getElementById("fee-minutes-input");
        if (hoursInput) hoursInput.value = Number(data.duration_hours || 0).toFixed(2);
        if (minutesInput) minutesInput.value = Number(data.duration_minutes || 0).toFixed(1);

        updateFeeResultUI({
            label: `Phí xe ${data.plate} (vào lúc ${data.time_in})`,
            hours: data.duration_hours,
            minutes: data.duration_minutes,
            feeVnd: data.fee_vnd,
            rate: data.rate_per_hour,
        });
    } catch (err) {
        console.warn("Fee lookup error:", err);
    }
}

