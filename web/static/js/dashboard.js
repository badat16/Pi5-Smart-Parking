/**
 * Realtime JavaScript Client for Smart Parking Web Dashboard (Raspberry Pi 5)
 * Polling interval: 500ms
 */

let userCamStream = null;
let isEditingPlate = false;
let adminPollTimerId = null;

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function formatVnd(amount) {
    const val = Math.max(0, Math.round(Number(amount || 0)));
    return `${val.toLocaleString("vi-VN")} ₫`;
}

document.addEventListener("DOMContentLoaded", () => {
    const pageType = document.body ? (document.body.dataset.page || "admin") : "admin";

    // Collapsible Sidebar (available on Guest, Admin, and Login pages)
    initSidebar();

    if (pageType === "admin") {
        // Start WebRTC ultra-low latency streams (works both online and offline on LAN)
        initWebRTCStream("tracking", "video-tracking", "stream-tracking", "tag-proto-tracking");
        initWebRTCStream("gate", "video-gate", "stream-gate", "tag-proto-gate");

        // Unified Admin telemetry polling (1 request per tick instead of 4; pauses when tab hidden)
        let adminPollInFlight = false;
        let lastSessionsSync = 0;

        const pollAdminDashboard = async (forceSessions = false) => {
            if (document.hidden || adminPollInFlight) return;
            adminPollInFlight = true;
            try {
                const res = await fetch("/api/admin/dashboard");
                if (!res.ok) return;
                const payload = await res.json();
                if (payload.system) renderSystemInfo(payload.system);
                if (payload.parking) renderParkingInfo(payload.parking);
                if (payload.status) renderStatusInfo(payload.status);
                const now = Date.now();
                if (payload.sessions && !isEditingPlate && (forceSessions || now - lastSessionsSync >= 2000)) {
                    renderRecentSessions(payload.sessions);
                    lastSessionsSync = now;
                }
            } catch (err) {
                console.warn("Admin dashboard telemetry poll error:", err);
            } finally {
                adminPollInFlight = false;
            }
        };

        pollAdminDashboard(true);
        adminPollTimerId = setInterval(() => pollAdminDashboard(false), 750);
        document.addEventListener("visibilitychange", () => {
            if (!document.hidden) {
                pollAdminDashboard(true);
            }
        });
    } else if (pageType === "guest") {
        // Guest Portal: Face Scan to Find Car(s)
        initUserFaceUpload();
    } else if (pageType === "reports") {
        // Admin Statistics, Search & Export Reports Page
        loadReportsData();
    }
});

// -------------------------------------------------------------
// Hideable / Collapsible Sidebar Controls
// -------------------------------------------------------------
function initSidebar() {
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            closeSidebar();
        }
    });
}

function toggleSidebar() {
    const sidebar = document.getElementById("app-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    if (!sidebar) return;

    const isOpen = sidebar.classList.toggle("open");
    sidebar.setAttribute("aria-hidden", isOpen ? "false" : "true");
    if (backdrop) {
        backdrop.classList.toggle("open", isOpen);
    }
}

function closeSidebar() {
    const sidebar = document.getElementById("app-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    if (sidebar) {
        sidebar.classList.remove("open");
        sidebar.setAttribute("aria-hidden", "true");
    }
    if (backdrop) {
        backdrop.classList.remove("open");
    }
}

function renderSystemInfo(data) {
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
}

async function fetchSystemInfo() {
    try {
        const res = await fetch("/api/system");
        if (!res.ok) return;
        renderSystemInfo(await res.json());
    } catch (err) {
        console.warn("System telemetry fetch error:", err);
    }
}

function renderParkingInfo(data) {
    const sumOcc = document.getElementById("sum-occupied");
    const sumVac = document.getElementById("sum-vacant");
    const sumPend = document.getElementById("sum-pending");
    if (sumOcc) sumOcc.innerText = data.total_occupied || 0;
    if (sumVac) sumVac.innerText = data.total_vacant || 0;
    if (sumPend) sumPend.innerText = data.pending_count || 0;

    // Render 12 slot cards (Admin)
    const isAdminPage = document.body && document.body.dataset.page === "admin";
    if (data.slots) {
        Object.keys(data.slots).forEach(slotId => {
            const slotData = data.slots[slotId];
            const cardEl = document.getElementById(`slot-${slotId}`);
            if (!cardEl) return;

            const statusEl = cardEl.querySelector(".slot-status");
            const infoEl = cardEl.querySelector(".slot-info");
            let delBtn = cardEl.querySelector(".slot-delete-btn");

            if (slotData.occupied) {
                cardEl.classList.remove("vacant");
                cardEl.classList.add("occupied");
                statusEl.innerText = "ĐANG ĐỖ";

                const plateTxt = slotData.plate && slotData.plate !== "UNKNOWN" ? slotData.plate : "";
                infoEl.innerText = plateTxt ? `${plateTxt}` : `Xe #${slotData.vehicle_id || '?'}`;

                if (isAdminPage) {
                    if (!delBtn) {
                        delBtn = document.createElement("button");
                        delBtn.type = "button";
                        delBtn.className = "slot-delete-btn";
                        delBtn.innerText = "✕";
                        delBtn.title = "Xóa xe và dữ liệu xe đang đỗ này";
                        cardEl.appendChild(delBtn);
                    }
                    const sid = slotData.session_id ?? null;
                    const tid = slotData.vehicle_id ?? null;
                    const label = plateTxt ? `Ô ${slotId} (${plateTxt})` : `Ô ${slotId} (Xe #${tid || '?'})`;
                    delBtn.onclick = (e) => {
                        e.stopPropagation();
                        deleteParkedVehicle({ sessionId: sid, trackId: tid, label });
                    };
                }
            } else {
                cardEl.classList.remove("occupied");
                cardEl.classList.add("vacant");
                statusEl.innerText = "TRỐNG";
                infoEl.innerText = "--";
                if (delBtn) delBtn.remove();
            }
        });
    }
}

async function fetchParkingInfo() {
    try {
        const res = await fetch("/api/parking");
        if (!res.ok) return;
        renderParkingInfo(await res.json());
    } catch (err) {
        console.warn("Parking occupancy fetch error:", err);
    }
}

function renderStatusInfo(data) {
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
}

async function fetchStatusInfo() {
    try {
        const res = await fetch("/api/status");
        if (!res.ok) return;
        renderStatusInfo(await res.json());
    } catch (err) {
        console.warn("Status fetch error:", err);
    }
}

function renderRecentSessions(data) {
    if (isEditingPlate) return;
    const tbody = document.getElementById("sessions-table-body");
    if (!tbody) return;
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

        const feeVal = isActive
            ? (sess.estimated_fee_vnd ?? 0)
            : (sess.fee_vnd ?? 0);
        const feeHtml = isActive
            ? `<span class="text-warning" title="Phí tạm tính">${formatVnd(feeVal)}</span>`
            : `<strong class="text-success">${formatVnd(feeVal)}</strong>`;

        const safePlate = escapeHtml(sess.plate || "");
        const safeLabel = escapeHtml(`Phiên #${sess.id} (${sess.plate || 'N/A'})`);
        const slotTag = sess.slot_id ? `<span class="slot-mini-tag" title="Vị trí đỗ">${escapeHtml(sess.slot_id)}</span>` : "";
        const hasPhoto = Boolean(sess.checkin_image || sess.checkout_image);
        const photoBtn = hasPhoto
            ? `<button type="button" class="row-photo-btn" title="Xem ảnh đối chiếu Vào / Ra" onclick="openSnapshotModal(${Number(sess.id)}, '${safePlate}', '${escapeHtml(sess.slot_id || '')}', '${escapeHtml(sess.checkin_image || '')}', '${escapeHtml(sess.checkout_image || '')}', '${escapeHtml(sess.time_in || '')}', '${escapeHtml(sess.time_out || '')}')">📷</button>`
            : "";
        const approveBtn = isActive
            ? `<button type="button" class="row-approve-btn" title="Duyệt mở cổng ra thủ công cho xe này" onclick="approveManualExit(${Number(sess.id)}, '${safePlate}')">✓</button>`
            : "";

        html += `
            <tr>
                <td>#${sess.id}</td>
                <td>
                    <strong class="text-accent editable-plate" title="Nhấp đúp (double-click) để sửa biển số" ondblclick="startEditPlate(this, ${Number(sess.id)}, '${safePlate}')">${safePlate}</strong>${slotTag}
                </td>
                <td>${escapeHtml(sess.person_name || 'Guest')}</td>
                <td>${escapeHtml(sess.time_in || '--')}</td>
                <td>${escapeHtml(sess.time_out || '--')}</td>
                <td>${durText}</td>
                <td>${feeHtml}</td>
                <td class="session-status-cell">
                    ${statusBadge}
                    <span class="row-hover-actions">
                        ${photoBtn}
                        ${approveBtn}
                        <button type="button" class="row-delete-btn" title="Xóa dữ liệu xe này" onclick="deleteParkedVehicle({ sessionId: ${Number(sess.id)}, trackId: null, label: '${safeLabel}' })">✕</button>
                    </span>
                </td>
            </tr>
        `;
    });
    tbody.innerHTML = html;
}

async function fetchRecentSessions() {
    if (isEditingPlate) return;
    try {
        const res = await fetch("/api/sessions");
        if (!res.ok) return;
        renderRecentSessions(await res.json());
    } catch (err) {
        console.warn("Sessions history fetch error:", err);
    }
}

function startEditPlate(el, sessionId, currentPlate) {
    if (!el || el.querySelector("input")) return;
    isEditingPlate = true;

    const td = el.parentElement;
    const originalText = currentPlate || el.innerText.trim();

    const input = document.createElement("input");
    input.type = "text";
    input.className = "inline-plate-input";
    input.value = originalText;
    input.title = "Enter để lưu, Esc để hủy";

    let finished = false;
    const restore = (text) => {
        isEditingPlate = false;
        const safeText = escapeHtml(text);
        td.innerHTML = `<strong class="text-accent editable-plate" title="Nhấp đúp (double-click) để sửa biển số" ondblclick="startEditPlate(this, ${Number(sessionId)}, '${safeText}')">${safeText}</strong>`;
    };

    const commit = async () => {
        if (finished) return;
        finished = true;
        const newPlate = input.value.trim().toUpperCase();
        if (!newPlate || newPlate === originalText.toUpperCase()) {
            restore(originalText);
            return;
        }

        input.disabled = true;
        try {
            const res = await fetch(`/api/admin/sessions/${Number(sessionId)}/plate`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ plate: newPlate }),
            });
            if (res.status === 401) {
                isEditingPlate = false;
                window.location.href = "/login?next=/admin";
                return;
            }
            const data = await res.json();
            if (!data.success) {
                alert(`Không thể sửa biển số: ${data.error || "Lỗi không xác định"}`);
                restore(originalText);
                return;
            }

            restore(data.plate || newPlate);
            if (document.body && document.body.dataset.page === "reports") {
                await loadReportsData();
            } else {
                await Promise.all([fetchParkingInfo(), fetchRecentSessions()]);
            }
        } catch (err) {
            alert(`Lỗi kết nối khi sửa biển số: ${err.message || err}`);
            restore(originalText);
        }
    };

    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            commit();
        } else if (e.key === "Escape") {
            e.preventDefault();
            finished = true;
            restore(originalText);
        }
    });
    input.addEventListener("blur", () => {
        commit();
    });

    td.innerHTML = "";
    td.appendChild(input);
    input.focus();
    input.select();
}

async function approveManualExit(sessionId, plate) {
    const label = plate ? `Phiên #${sessionId} (${plate})` : `Phiên #${sessionId}`;
    if (!confirm(`Xác nhận DUYỆT MỞ CỔNG RA THỦ CÔNG cho ${label}?`)) {
        return;
    }

    try {
        const res = await fetch(`/api/admin/sessions/${Number(sessionId)}/approve_exit`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
        });
        if (res.status === 401) {
            window.location.href = "/login?next=/admin";
            return;
        }
        const data = await res.json();
        if (!data.success) {
            alert(`Không thể duyệt mở cổng: ${data.error || "Lỗi không xác định"}`);
            return;
        }

        if (document.body && document.body.dataset.page === "reports") {
            await loadReportsData();
        } else {
            await Promise.all([fetchParkingInfo(), fetchStatusInfo(), fetchRecentSessions()]);
        }
    } catch (err) {
        alert(`Lỗi kết nối khi duyệt mở cổng: ${err.message || err}`);
    }
}

async function deleteParkedVehicle({ sessionId = null, trackId = null, label = "" }) {
    const targetName = label || (sessionId ? `Phiên #${sessionId}` : `Xe #${trackId}`);
    if (!confirm(`Bạn có chắc chắn muốn xóa ${targetName} và dữ liệu đỗ xe liên quan không?`)) {
        return;
    }

    try {
        const res = await fetch("/api/admin/delete_vehicle", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: sessionId,
                track_id: trackId,
            }),
        });
        if (res.status === 401) {
            window.location.href = "/login?next=/admin";
            return;
        }
        const data = await res.json();
        if (!data.success) {
            alert(`Không thể xóa xe: ${data.error || "Lỗi không xác định"}`);
            return;
        }
        // Immediately refresh Admin UI tables & parking map (or reports page)
        if (document.body && document.body.dataset.page === "reports") {
            await loadReportsData();
        } else {
            await Promise.all([fetchParkingInfo(), fetchRecentSessions()]);
        }
    } catch (err) {
        alert(`Lỗi kết nối khi xóa xe: ${err.message || err}`);
    }
}

async function triggerAction(actionName) {
    try {
        const res = await fetch(`/api/action/${actionName}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" }
        });
        if (res.status === 401) {
            window.location.href = "/login?next=/admin";
            return;
        }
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

async function shutdownSystem() {
    if (!confirm("Bạn có chắc chắn muốn TẮT CHƯƠNG TRÌNH Smart Parking không?\n\nCamera, AI tracking, barrier và Web Dashboard sẽ dừng hoạt động an toàn.")) {
        return;
    }

    try {
        const res = await fetch("/api/admin/shutdown", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
        });
        if (res.status === 401) {
            window.location.href = "/login?next=/admin";
            return;
        }
        const data = await res.json();
        if (!data.success) {
            alert(`Không thể tắt hệ thống: ${data.error || "Lỗi không xác định"}`);
            return;
        }

        // Stop polling & close video streams cleanly as the server shuts down
        if (adminPollTimerId) {
            clearInterval(adminPollTimerId);
            adminPollTimerId = null;
        }
        stopUserCamera();
        Object.values(peerConnections).forEach(pc => {
            try { pc.close(); } catch (e) {}
        });
        closeSidebar();

        const bannerEl = document.getElementById("system-status-banner");
        if (bannerEl) {
            bannerEl.querySelector(".banner-title").innerText = "⏻ ĐANG TẮT CHƯƠNG TRÌNH SMART PARKING AN TOÀN...";
            bannerEl.querySelector(".banner-sub").innerText = "Servo barrier đã đóng, camera & database đã giải phóng. Có thể đóng tab trình duyệt này.";
            bannerEl.style.borderLeftColor = "#EF4444";
        }
        alert(data.message || "Hệ thống đang tắt an toàn.");
    } catch (err) {
        alert(`Lỗi kết nối khi gửi lệnh tắt hệ thống: ${err.message || err}`);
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

        // Local LAN direct ICE candidates work cleanly both ONLINE and OFFLINE without STUN stalls
        const pc = new RTCPeerConnection({ iceServers: [] });
        peerConnections[streamName] = pc;

        // Indicate that client only wants to receive video
        pc.addTransceiver("video", { direction: "recvonly" });

        pc.ontrack = (event) => {
            if (event.track.kind === "video") {
                const stream = event.streams && event.streams[0] ? event.streams[0] : new MediaStream([event.track]);
                videoEl.srcObject = stream;
                videoEl.style.display = "block";
                if (imgEl) {
                    imgEl.style.display = "none";
                    imgEl.removeAttribute("src");
                }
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

        // Wait for ICE gathering to collect local host candidates (short 500ms cap for offline/online speed)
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
                setTimeout(resolve, 500);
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

        const vehicles = Array.isArray(data.vehicles) && data.vehicles.length > 0
            ? data.vehicles
            : [data];

        const headerTitle = vehicles.length > 1
            ? `✅ TÌM THẤY ${vehicles.length} XE KHỚP KHUÔN MẶT`
            : "✅ ĐÃ TÌM THẤY XE CỦA BẠN";

        const cardsHtml = vehicles.map((v, idx) => {
            const simPct = (Number(v.similarity || 0) * 100).toFixed(1);
            const hoursDisplay = Number(v.duration_hours || 0).toFixed(2);
            const feeDisplay = formatVnd(v.estimated_fee_vnd ?? 0);
            const cardTitle = vehicles.length > 1
                ? `<div class="matched-vehicle-title"><strong>🚗 Xe #${idx + 1} • ${escapeHtml(v.plate)}</strong><span class="find-result-badge ok">Khớp ${simPct}%</span></div>`
                : "";

            return `
                <div class="matched-vehicle-card">
                    ${cardTitle}
                    <div class="find-result-grid">
                        <div class="find-result-item">
                            <span class="lbl">Biển số xe</span>
                            <span class="val text-accent">${escapeHtml(v.plate)}</span>
                        </div>
                        <div class="find-result-item highlight-slot">
                            <span class="lbl">Vị trí đỗ</span>
                            <span class="val">${escapeHtml(v.slot_display)}</span>
                        </div>
                        <div class="find-result-item">
                            <span class="lbl">Thời gian đã gửi</span>
                            <span class="val">${Number(v.duration_minutes).toFixed(1)} phút (${hoursDisplay} giờ)</span>
                        </div>
                        <div class="find-result-item highlight-fee">
                            <span class="lbl">Phí dịch vụ tạm tính</span>
                            <span class="val text-warning">${feeDisplay}</span>
                        </div>
                        <div class="find-result-item">
                            <span class="lbl">Giờ vào bãi</span>
                            <span class="val">${escapeHtml(v.time_in)}</span>
                        </div>
                        <div class="find-result-item">
                            <span class="lbl">Độ khớp khuôn mặt</span>
                            <span class="val text-success">${simPct}%</span>
                        </div>
                    </div>
                </div>
            `;
        }).join("");

        const singleSimPct = (Number(vehicles[0].similarity || 0) * 100).toFixed(1);
        const topBadge = vehicles.length > 1
            ? `<span class="find-result-badge ok">${vehicles.length} xe đang gửi</span>`
            : `<span class="find-result-badge ok">Khớp ${singleSimPct}%</span>`;

        const miniMapHtml = buildGuestParkingMapHtml(vehicles);

        resultPanel.innerHTML = `
            <div class="find-result-card">
                <div class="find-result-header">
                    <strong>${headerTitle}</strong>
                    ${topBadge}
                </div>
                <div class="matched-vehicles-list">
                    ${cardsHtml}
                </div>
                ${miniMapHtml}
            </div>
        `;
    } catch (err) {
        renderFindCarMessage("err", "Lỗi kết nối máy chủ", `Không thể gửi ảnh nhận diện: ${err.message || err}`);
    }
}

function buildGuestParkingMapHtml(vehicles) {
    const slotToPlate = {};
    let hasLocatedSlot = false;
    (vehicles || []).forEach(v => {
        if (v && v.slot_id) {
            const sid = String(v.slot_id).trim().toUpperCase();
            slotToPlate[sid] = v.plate || "XE CỦA BẠN";
            hasLocatedSlot = true;
        }
    });

    const zones = [
        { code: "A", title: "KHU A (Trái Trên)", slots: ["A1", "A2", "A3"] },
        { code: "B", title: "KHU B (Phải Trên)", slots: ["B1", "B2", "B3"] },
        { code: "C", title: "KHU C (Trái Dưới)", slots: ["C1", "C2", "C3"] },
        { code: "D", title: "KHU D (Phải Dưới)", slots: ["D1", "D2", "D3"] },
    ];

    const zonesHtml = zones.map(z => {
        const slotsHtml = z.slots.map(sid => {
            const plate = slotToPlate[sid];
            if (plate) {
                return `
                    <div class="guest-map-slot is-found" title="Xe của bạn đang đỗ tại ô ${sid} (${escapeHtml(plate)})">
                        <span class="guest-slot-code">🚗 ${sid}</span>
                        <span class="guest-slot-plate">${escapeHtml(plate)}</span>
                    </div>
                `;
            }
            return `
                <div class="guest-map-slot">
                    <span class="guest-slot-code">${sid}</span>
                </div>
            `;
        }).join("");

        return `
            <div class="guest-map-zone">
                <div class="guest-map-zone-title">${z.title}</div>
                <div class="guest-map-slots-row">${slotsHtml}</div>
            </div>
        `;
    }).join("");

    const mapHint = hasLocatedSlot
        ? "Ô sáng nhấp nháy là vị trí xe của bạn đang đỗ so với cổng Vào / Ra"
        : "Xe đang di chuyển trong bãi hoặc chưa vào cố định trong ô đỗ";

    return `
        <div class="guest-mini-map">
            <div class="guest-map-header">
                <strong>🗺️ BẢN ĐỒ VỊ TRÍ XE CỦA BẠN</strong>
                <span class="guest-map-gate-tag">↓ LỐI VÀO &nbsp;|&nbsp; ↑ LỐI RA</span>
            </div>
            <div class="guest-map-grid">
                ${zonesHtml}
            </div>
            <div class="guest-map-hint">${mapHint}</div>
        </div>
    `;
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
// Admin Reports, Statistics, Search & CSV/Excel Export
// -------------------------------------------------------------
function getReportFilterParams() {
    const q = (document.getElementById("filter-q")?.value || "").trim();
    const status = document.getElementById("filter-status")?.value || "all";
    const dateFrom = document.getElementById("filter-date-from")?.value || "";
    const dateTo = document.getElementById("filter-date-to")?.value || "";

    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (status && status !== "all") params.set("status", status);
    if (dateFrom) params.set("date_from", dateFrom);
    if (dateTo) params.set("date_to", dateTo);
    return params;
}

function resetReportFilters() {
    const qEl = document.getElementById("filter-q");
    const stEl = document.getElementById("filter-status");
    const dfEl = document.getElementById("filter-date-from");
    const dtEl = document.getElementById("filter-date-to");
    if (qEl) qEl.value = "";
    if (stEl) stEl.value = "all";
    if (dfEl) dfEl.value = "";
    if (dtEl) dtEl.value = "";
    loadReportsData();
}

function exportReport(format) {
    const params = getReportFilterParams();
    const endpoint = format === "excel" ? "/api/admin/export/excel" : "/api/admin/export/csv";
    const qs = params.toString();
    window.location.href = qs ? `${endpoint}?${qs}` : endpoint;
}

async function loadReportsData() {
    const params = getReportFilterParams();
    const statsParams = new URLSearchParams();
    if (params.get("date_from")) statsParams.set("date_from", params.get("date_from"));
    if (params.get("date_to")) statsParams.set("date_to", params.get("date_to"));

    try {
        const [statsRes, searchRes] = await Promise.all([
            fetch(`/api/admin/stats?${statsParams.toString()}`),
            fetch(`/api/admin/sessions/search?${params.toString()}`),
        ]);

        if (statsRes.status === 401 || searchRes.status === 401) {
            window.location.href = "/login?next=/admin/reports";
            return;
        }

        if (statsRes.ok) {
            const statsData = await statsRes.json();
            if (statsData.success && statsData.stats) {
                renderReportStats(statsData.stats);
            }
        }

        if (searchRes.ok) {
            const searchData = await searchRes.json();
            if (searchData.success) {
                renderReportTable(searchData.sessions || [], searchData.total || 0);
            }
        }
    } catch (err) {
        console.warn("Reports fetch error:", err);
    }
}

function renderReportStats(stats) {
    const setText = (id, text) => {
        const el = document.getElementById(id);
        if (el) el.innerText = text;
    };

    setText("stat-total", stats.total_sessions ?? 0);
    setText("stat-active", stats.active_sessions ?? 0);
    setText("stat-completed", stats.completed_sessions ?? 0);
    setText("stat-unique", `Biển số duy nhất: ${stats.unique_plates ?? 0}`);
    setText("stat-today-in", `Hôm nay: ${stats.today_entries ?? 0} lượt`);
    setText("stat-today-out", `Hôm nay: ${stats.today_exits ?? 0} lượt`);
    setText("stat-avg-dur", `${Number(stats.avg_duration_minutes || 0).toFixed(1)} phút`);
    setText("stat-max-dur", `Lâu nhất: ${Number(stats.max_duration_minutes || 0).toFixed(1)} phút`);
    setText("stat-revenue", formatVnd(stats.total_revenue_vnd ?? 0));
    setText("stat-today-rev", `Hôm nay: ${formatVnd(stats.today_revenue_vnd ?? 0)}`);

    // Daily bar chart
    const dailyEl = document.getElementById("chart-daily");
    if (dailyEl) {
        const daily = stats.daily_counts || [];
        if (daily.length === 0) {
            dailyEl.innerHTML = `<div class="empty-msg">Chưa có dữ liệu lưu lượng theo ngày</div>`;
        } else {
            const maxVal = Math.max(1, ...daily.map(d => d.entries || 0));
            dailyEl.innerHTML = daily.map(d => {
                const pct = Math.max(4, Math.round(((d.entries || 0) / maxVal) * 100));
                const shortDate = (d.date || "").slice(5); // MM-DD
                return `
                    <div class="bar-col" title="${escapeHtml(d.date)}: ${d.entries} vào / ${d.exits} ra">
                        <span class="bar-count">${d.entries}</span>
                        <div class="bar-fill" style="height: ${pct}%;"></div>
                        <span class="bar-label">${escapeHtml(shortDate)}</span>
                    </div>
                `;
            }).join("");
        }
    }

    // Hourly peak distribution chart
    const hourlyEl = document.getElementById("chart-hourly");
    if (hourlyEl) {
        const hourly = stats.hourly_distribution || [];
        const maxH = Math.max(1, ...hourly.map(h => h.count || 0));
        hourlyEl.innerHTML = hourly.map((h, idx) => {
            const pct = h.count > 0 ? Math.max(8, Math.round((h.count / maxH) * 100)) : 2;
            const showLabel = idx % 3 === 0 ? `${idx}h` : "";
            return `
                <div class="hour-bar-col" title="${h.hour}: ${h.count} lượt vào">
                    <div class="hour-bar-fill" style="height: ${pct}%; opacity: ${h.count > 0 ? 1 : 0.22};"></div>
                    <span class="hour-bar-label">${showLabel}</span>
                </div>
            `;
        }).join("");
    }

    // Top plates pills
    const topEl = document.getElementById("top-plates-list");
    if (topEl) {
        const tops = stats.top_plates || [];
        if (tops.length === 0) {
            topEl.innerHTML = `<span class="text-secondary">Chưa có dữ liệu</span>`;
        } else {
            topEl.innerHTML = tops.map(t => `
                <span class="top-plate-pill">
                    <strong>${escapeHtml(t.plate)}</strong>
                    <span>${t.visits} lượt</span>
                </span>
            `).join("");
        }
    }
}

function renderReportTable(sessions, total) {
    const countEl = document.getElementById("reports-total-count");
    if (countEl) countEl.innerText = total;

    const tbody = document.getElementById("reports-table-body");
    if (!tbody) return;

    if (!sessions || sessions.length === 0) {
        tbody.innerHTML = `<tr><td colspan="9" class="empty-msg">Không tìm thấy phiên gửi xe nào phù hợp bộ lọc.</td></tr>`;
        return;
    }

    tbody.innerHTML = sessions.map(sess => {
        const isActive = sess.active == 1;
        const statusBadge = isActive
            ? `<span class="badge-active text-success">● ĐANG ĐỖ</span>`
            : `<span class="badge-closed text-secondary">✓ ĐÃ RA</span>`;

        const durMin = isActive
            ? (sess.current_duration_minutes ?? sess.duration_minutes)
            : sess.duration_minutes;
        const durText = (durMin !== null && durMin !== undefined)
            ? `${Number(durMin).toFixed(1)} phút`
            : "--";

        const feeVal = isActive
            ? (sess.estimated_fee_vnd ?? 0)
            : (sess.fee_vnd ?? 0);
        const feeHtml = isActive
            ? `<span class="text-warning" title="Phí tạm tính">${formatVnd(feeVal)}</span>`
            : `<strong class="text-success">${formatVnd(feeVal)}</strong>`;

        const scoreText = (sess.match_score !== null && sess.match_score !== undefined)
            ? `${(Number(sess.match_score) * 100).toFixed(1)}%`
            : "--";

        const safePlate = escapeHtml(sess.plate || "");
        const safeLabel = escapeHtml(`Phiên #${sess.id} (${sess.plate || 'N/A'})`);
        const slotTag = sess.slot_id ? `<span class="slot-mini-tag" title="Vị trí đỗ">${escapeHtml(sess.slot_id)}</span>` : "";
        const hasPhoto = Boolean(sess.checkin_image || sess.checkout_image);
        const photoBtn = hasPhoto
            ? `<button type="button" class="row-photo-btn" title="Xem ảnh đối chiếu Vào / Ra" onclick="openSnapshotModal(${Number(sess.id)}, '${safePlate}', '${escapeHtml(sess.slot_id || '')}', '${escapeHtml(sess.checkin_image || '')}', '${escapeHtml(sess.checkout_image || '')}', '${escapeHtml(sess.time_in || '')}', '${escapeHtml(sess.time_out || '')}')">📷</button>`
            : "";
        const approveBtn = isActive
            ? `<button type="button" class="row-approve-btn" title="Duyệt mở cổng ra thủ công cho xe này" onclick="approveManualExit(${Number(sess.id)}, '${safePlate}')">✓</button>`
            : "";
        return `
            <tr>
                <td>#${sess.id}</td>
                <td>
                    <strong class="text-accent editable-plate" title="Nhấp đúp (double-click) để sửa biển số" ondblclick="startEditPlate(this, ${Number(sess.id)}, '${safePlate}')">${safePlate}</strong>${slotTag}
                </td>
                <td>${escapeHtml(sess.person_name || 'Guest')}</td>
                <td>${escapeHtml(sess.time_in || '--')}</td>
                <td>${escapeHtml(sess.time_out || '--')}</td>
                <td>${durText}</td>
                <td>${feeHtml}</td>
                <td>${scoreText}</td>
                <td class="session-status-cell">
                    ${statusBadge}
                    <span class="row-hover-actions">
                        ${photoBtn}
                        ${approveBtn}
                        <button type="button" class="row-delete-btn" title="Xóa dữ liệu xe này" onclick="deleteParkedVehicle({ sessionId: ${Number(sess.id)}, trackId: null, label: '${safeLabel}' })">✕</button>
                    </span>
                </td>
            </tr>
        `;
    }).join("");
}

function openSnapshotModal(sessionId, plate, slotId, checkinImg, checkoutImg, timeIn, timeOut) {
    const modal = document.getElementById("snapshot-modal");
    const titleEl = document.getElementById("snapshot-modal-title");
    const bodyEl = document.getElementById("snapshot-modal-body");
    if (!modal || !bodyEl) return;

    const slotTxt = slotId ? ` • Ô ${slotId}` : "";
    if (titleEl) {
        titleEl.innerText = `📷 Ảnh đối chiếu Phiên #${sessionId} — ${plate}${slotTxt}`;
    }

    const inHtml = checkinImg
        ? `<img src="/api/admin/snapshots/${encodeURIComponent(checkinImg)}" alt="Ảnh Check-in">`
        : `<div class="snapshot-empty">Chưa có ảnh Check-in</div>`;

    const outHtml = checkoutImg
        ? `<img src="/api/admin/snapshots/${encodeURIComponent(checkoutImg)}" alt="Ảnh Check-out">`
        : `<div class="snapshot-empty">Xe chưa ra hoặc chưa có ảnh Check-out</div>`;

    bodyEl.innerHTML = `
        <div class="snapshot-box">
            <div class="snapshot-box-title">📥 ẢNH VÀO (CHECK-IN) ${timeIn ? '• ' + escapeHtml(timeIn) : ''}</div>
            ${inHtml}
        </div>
        <div class="snapshot-box">
            <div class="snapshot-box-title">📤 ẢNH RA (CHECK-OUT) ${timeOut ? '• ' + escapeHtml(timeOut) : ''}</div>
            ${outHtml}
        </div>
    `;
    modal.classList.add("open");
}

function closeSnapshotModal() {
    const modal = document.getElementById("snapshot-modal");
    if (modal) modal.classList.remove("open");
}

