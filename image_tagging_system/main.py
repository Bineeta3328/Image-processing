import cv2
import time
import warnings
warnings.filterwarnings("ignore")

from logic import ObjectTaggerLogic


# ---------------- UI HELPERS ----------------
def clamp_text(text, max_chars=45):
    if text is None:
        return ""
    text = str(text)
    return text if len(text) <= max_chars else text[:max_chars - 3] + "..."

def status_color(status):
    s = (status or "").lower()
    if "✅" in s or "saved" in s or "recognized" in s:
        return (0, 200, 0)
    if "error" in s or "duplicate" in s or "no object" in s or "no match" in s:
        return (0, 0, 255)
    if "enter" in s or "waiting" in s:
        return (0, 255, 255)
    return (255, 255, 255)

def draw_shadow_box(img, x, y, w, h, alpha=0.6):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 80), 1)

def draw_header(img, title="IMAGE TAGGING SYSTEM"):
    h, w = img.shape[:2]
    draw_shadow_box(img, 0, 0, w, 55, alpha=0.7)
    cv2.putText(img, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(img, "Image processing Assignment", (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

def draw_sidebar(img, db_count, show_help=False):
    h, w = img.shape[:2]
    panel_w = 260
    draw_shadow_box(img, 0, 55, panel_w, h - 55, alpha=0.65)

    y = 90
    cv2.putText(img, "CONTROLS", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    y += 30
    lines = [
        "C : Capture & Tag",
        "R : Recognize",
        "H : Help (toggle)",
        "Q : Quit"
    ]
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)
        y += 28

    y += 10
    cv2.putText(img, "DATABASE", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    y += 30
    cv2.putText(img, f"Items saved: {db_count}", (20, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)

    if show_help:
        modal_w, modal_h = 520, 260
        mx = (w - modal_w) // 2
        my = (h - modal_h) // 2
        draw_shadow_box(img, mx, my, modal_w, modal_h, alpha=0.75)
        cv2.putText(img, "HELP", (mx + 20, my + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        help_lines = [
            "C: Capture current frame then type Tag + Description",
            "R: Recognize object (ONLY best match shown)",
            "If no object -> 'No object found'",
            "If unknown -> 'No match found, press C to capture'"
        ]
        yy = my + 80
        for hl in help_lines:
            cv2.putText(img, hl, (mx + 20, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)
            yy += 35

def draw_status_bar(img, status_text):
    h, w = img.shape[:2]
    bar_h = 40
    draw_shadow_box(img, 0, h - bar_h, w, bar_h, alpha=0.7)
    cv2.putText(img, status_text, (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color(status_text), 2)

def draw_input_box(img, input_field, input_text):
    h, w = img.shape[:2]
    x, y, bw, bh = 280, 70, w - 300, 80
    draw_shadow_box(img, x, y, bw, bh, alpha=0.75)

    label = "TAG" if input_field == "tag" else "DESCRIPTION"
    cv2.putText(img, f"INPUT: {label}", (x + 15, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    display_text = clamp_text(input_text, 70) + "_"
    cv2.putText(img, display_text, (x + 15, y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

def draw_result_card(img, recognized_tag, recognized_desc, recognized_score, recognition_attempted):
    """
    Only draw if we have a confirmed match.
    """
    if not recognition_attempted:
        return
    if not recognized_tag:
        return

    h, w = img.shape[:2]
    x, y, cw, ch = 280, 165, w - 300, 145
    draw_shadow_box(img, x, y, cw, ch, alpha=0.70)

    cv2.putText(img, "RECOGNITION (BEST MATCH)", (x + 15, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.putText(img, f"Tag: {clamp_text(recognized_tag, 35)}", (x + 15, y + 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.putText(img, f"Desc: {clamp_text(recognized_desc, 60)}", (x + 15, y + 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(img, f"Confidence: {int(recognized_score * 100)}%", (x + 15, y + 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)

def validate_input(text, field_type="tag"):
    if not text or len(text.strip()) == 0:
        return False
    if field_type == "tag" and len(text) > 50:
        return False
    if field_type == "description" and len(text) > 200:
        return False
    return True


# ---------------- MAIN APP ----------------
def main():
    logic = ObjectTaggerLogic(
        match_threshold=0.78,          # increase for even stricter
        duplicate_threshold=0.95,
        no_object_edge_threshold=55.0,
        no_object_var_threshold=18.0,
    )

    print("Initializing camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    time.sleep(1)

    if not cap.isOpened():
        print("Error: Camera not found or not accessible!")
        for i in range(1, 5):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                print(f"Camera found at index {i}")
                break
        else:
            print("No camera found!")
            return

    status_text = "Status: Waiting for input..."
    show_help = False

    # Input flow
    input_mode = False
    input_text = ""
    input_field = "tag"
    temp_tag = ""
    temp_desc = ""
    last_frame = None

    # Recognition state
    recognition_attempted = False
    recognized_tag = None
    recognized_desc = None
    recognized_score = 0.0

    # Preview after save
    show_preview = False
    preview_img = None
    preview_tag = ""
    preview_desc = ""

    image_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                status_text = "Error: Could not read frame from camera"
                break

            display = frame.copy()

            # DB count refresh
            if image_counter % 20 == 0:
                db_count = logic.db_count()

            # UI
            draw_header(display)
            draw_sidebar(display, db_count=db_count, show_help=show_help)

            if input_mode:
                draw_input_box(display, input_field, input_text)

            draw_result_card(display, recognized_tag, recognized_desc, recognized_score, recognition_attempted)
            draw_status_bar(display, status_text)

            # Preview small thumbnail
            if show_preview and preview_img is not None:
                try:
                    h, w = preview_img.shape[:2]
                    preview = cv2.resize(preview_img, (max(w // 3, 120), max(h // 3, 120)))
                    x_offset, y_offset = 20, 320
                    if y_offset + preview.shape[0] < display.shape[0] - 50:
                        display[y_offset:y_offset + preview.shape[0], x_offset:x_offset + preview.shape[1]] = preview
                        cv2.putText(display, f"Tag: {clamp_text(preview_tag, 22)}",
                                    (x_offset, y_offset + preview.shape[0] + 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                        cv2.putText(display, f"Desc: {clamp_text(preview_desc, 26)}",
                                    (x_offset, y_offset + preview.shape[0] + 55),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                except Exception:
                    pass

            cv2.imshow("Camera", display)
            key = cv2.waitKey(1) & 0xFF
            image_counter += 1

            # ---------------- INPUT MODE ----------------
            if input_mode:
                if key in (13, 10):  # Enter
                    if input_field == "tag":
                        if validate_input(input_text, "tag"):
                            temp_tag = input_text.strip()
                            input_text = ""
                            input_field = "description"
                            status_text = "Now enter description (press Enter when done)..."
                        else:
                            status_text = "Invalid tag! (1-50 characters)"
                    else:
                        if validate_input(input_text, "description"):
                            temp_desc = input_text.strip()
                            input_mode = False
                            input_text = ""
                            input_field = "tag"

                            if last_frame is None:
                                status_text = "Error: No frame captured"
                                continue

                            ok, msg, prev, _fname = logic.save_new_item(last_frame, temp_tag, temp_desc)
                            status_text = msg

                            if ok:
                                show_preview = True
                                preview_img = prev
                                preview_tag = temp_tag
                                preview_desc = temp_desc
                            else:
                                show_preview = False
                                preview_img = None

                            # Reset recognition state
                            recognition_attempted = False
                            recognized_tag = None
                            recognized_desc = None
                            recognized_score = 0.0
                        else:
                            status_text = "Invalid description! (1-200 characters)"

                elif key == 8:  # Backspace
                    input_text = input_text[:-1]
                elif 32 <= key <= 126:
                    input_text += chr(key)
                continue

            # ---------------- NORMAL MODE ----------------
            if key == ord("q"):
                break

            elif key == ord("h"):
                show_help = not show_help
                status_text = "Help toggled"

            elif key == ord("c"):
                # Capture mode
                input_mode = True
                input_text = ""
                input_field = "tag"
                temp_tag = ""
                temp_desc = ""
                last_frame = frame.copy()
                status_text = "Enter tag (press Enter to continue)..."

                # Hide recognition + preview
                recognition_attempted = False
                recognized_tag = None
                recognized_desc = None
                recognized_score = 0.0
                show_preview = False
                preview_img = None

            elif key == ord("r"):
                recognition_attempted = True
                show_preview = False
                preview_img = None

                # 1) No object check
                if not logic.is_object_present(frame):
                    recognized_tag = None
                    recognized_desc = None
                    recognized_score = 0.0
                    status_text = "No object found"
                    continue

                db = logic.load_database()
                if not db:
                    recognized_tag = None
                    recognized_desc = None
                    recognized_score = 0.0
                    status_text = "Database empty! Press C to capture object"
                    continue

                frame_emb = logic.embedding_from_frame(frame)
                score, entry = logic.best_match(frame_emb, db)

                if entry is not None and score >= logic.match_threshold:
                    recognized_tag = entry["tag"]
                    recognized_desc = entry["description"]
                    recognized_score = score
                    status_text = f"Recognized: {recognized_tag} ({int(score * 100)}%)"
                else:
                    recognized_tag = None
                    recognized_desc = None
                    recognized_score = 0.0
                    status_text = "No match found, press C to capture object"

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Application closed")


if __name__ == "__main__":
    main()
