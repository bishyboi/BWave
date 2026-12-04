"""Direct image selection with independently resizable edges and a cursor magnifier."""

from __future__ import annotations

import base64

import cv2 as cv
import numpy as np
import streamlit as st

from bwave.models import Roi

_SELECTOR = st.components.v2.component(
    "bwave_roi_selector",
    html="""
    <div class="editor">
      <canvas class="frame" tabindex="0" role="img"></canvas>
      <canvas class="loupe" width="160" height="160" aria-hidden="true"></canvas>
      <output class="dimensions" aria-live="polite"></output>
    </div>
    """,
    css="""
    .editor { position: relative; width: 100%; }
    .frame { display: block; max-width: 100%; touch-action: none; cursor: crosshair;
             outline-offset: 2px; border-radius: 6px; }
    .frame:focus-visible { outline: 2px solid var(--st-primary-color, #008b85); }
    .loupe { display: none; position: absolute; width: 160px; height: 160px;
             border: 2px solid white; border-radius: 4px; pointer-events: none;
             box-shadow: 0 2px 8px #0008; background: #111; z-index: 1; }
    .dimensions { display: block; min-height: 1.5em; padding-top: 6px;
                  color: var(--st-text-color); font: inherit;
                  font-variant-numeric: tabular-nums; font-size: 0.875rem; }
    """,
    js="""
    const instances = new WeakMap();
    export default function ({ data, parentElement, setStateValue }) {
      instances.get(parentElement)?.();
      const editor = parentElement.querySelector('.editor');
      const canvas = parentElement.querySelector('.frame');
      const loupe = parentElement.querySelector('.loupe');
      const output = parentElement.querySelector('.dimensions');
      const context = canvas.getContext('2d');
      const zoom = loupe.getContext('2d');
      const image = new Image();
      const width = data.width;
      const height = data.height;
      let box = [...data.roi];
      let drag = null;
      canvas.width = width;
      canvas.height = height;
      canvas.style.aspectRatio = `${width} / ${height}`;
      canvas.setAttribute('aria-label', data.label);
      const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

      function handles() {
        const [left, top, right, bottom] = box;
        const middleX = (left + right) / 2;
        const middleY = (top + bottom) / 2;
        return [
          ['nw', left, top], ['n', middleX, top], ['ne', right, top],
          ['e', right, middleY], ['se', right, bottom], ['s', middleX, bottom],
          ['sw', left, bottom], ['w', left, middleY],
        ];
      }

      function draw() {
        if (!image.complete || !image.naturalWidth) return;
        context.clearRect(0, 0, width, height);
        context.drawImage(image, 0, 0, width, height);
        const [left, top, right, bottom] = box;
        context.fillStyle = '#0005';
        context.fillRect(0, 0, width, top);
        context.fillRect(0, bottom, width, height - bottom);
        context.fillRect(0, top, left, bottom - top);
        context.fillRect(right, top, width - right, bottom - top);
        const ratio = width / Math.max(canvas.getBoundingClientRect().width, 1);
        context.strokeStyle = data.color;
        context.lineWidth = 2 * ratio;
        context.strokeRect(left, top, right - left, bottom - top);
        for (const [, handleX, handleY] of handles()) {
          context.fillStyle = data.color;
          context.fillRect(handleX - 4 * ratio, handleY - 4 * ratio, 8 * ratio, 8 * ratio);
        }
        output.textContent = `x ${left}, y ${top}  |  ${right - left} × ${bottom - top} px`;
        canvas.setAttribute('aria-description', output.textContent);
      }

      function position(event) {
        const rect = canvas.getBoundingClientRect();
        return [
          clamp(Math.round((event.clientX - rect.left) * width / rect.width), 0, width),
          clamp(Math.round((event.clientY - rect.top) * height / rect.height), 0, height),
        ];
      }

      function hitTest(point) {
        const [pointerX, pointerY] = point;
        const tolerance = 10 * width / Math.max(canvas.getBoundingClientRect().width, 1);
        let nearest = null;
        let nearestDistance = Infinity;
        for (const [name, handleX, handleY] of handles()) {
          const distance = Math.hypot(pointerX - handleX, pointerY - handleY);
          if (distance <= tolerance && distance < nearestDistance) {
            nearest = name;
            nearestDistance = distance;
          }
        }
        if (nearest) return nearest;
        const [left, top, right, bottom] = box;
        if (pointerX >= left - tolerance && pointerX <= right + tolerance) {
          if (Math.abs(pointerY - top) <= tolerance) return 'n';
          if (Math.abs(pointerY - bottom) <= tolerance) return 's';
        }
        if (pointerY >= top - tolerance && pointerY <= bottom + tolerance) {
          if (Math.abs(pointerX - left) <= tolerance) return 'w';
          if (Math.abs(pointerX - right) <= tolerance) return 'e';
        }
        return pointerX > left && pointerX < right && pointerY > top && pointerY < bottom
          ? 'move' : 'draw';
      }

      function magnify(event, point) {
        if (!image.complete || !image.naturalWidth) return;
        const rect = canvas.getBoundingClientRect();
        const size = Math.min(160, rect.width * 0.45);
        loupe.style.width = `${size}px`;
        loupe.style.height = `${size}px`;
        loupe.style.display = 'block';
        const pointerX = event.clientX - rect.left;
        const pointerY = event.clientY - rect.top;
        let left = pointerX + 24;
        if (left + size + 4 > rect.width) left = pointerX - size - 24;
        loupe.style.left = `${clamp(left, 0, Math.max(0, rect.width - size - 4))}px`;
        loupe.style.top = `${clamp(pointerY - size - 20, 0,
          Math.max(0, rect.height - size - 4))}px`;
        const span = 40;
        zoom.fillStyle = '#111';
        zoom.fillRect(0, 0, 160, 160);
        zoom.imageSmoothingEnabled = false;
        zoom.drawImage(image, point[0] - span / 2, point[1] - span / 2,
          span, span, 0, 0, 160, 160);
        zoom.strokeStyle = data.color;
        zoom.lineWidth = 1;
        zoom.beginPath();
        zoom.moveTo(80, 0); zoom.lineTo(80, 160);
        zoom.moveTo(0, 80); zoom.lineTo(160, 80);
        zoom.stroke();
      }

      function commit() {
        setStateValue('roi', box);
      }

      canvas.onpointerdown = (event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        canvas.focus({ preventScroll: true });
        const point = position(event);
        drag = { start: point, original: [...box], mode: hitTest(point) };
        canvas.setPointerCapture(event.pointerId);
        magnify(event, point);
      };

      canvas.onpointermove = (event) => {
        const point = position(event);
        const mode = drag ? drag.mode : hitTest(point);
        canvas.style.cursor = mode === 'move' ? 'move'
          : mode === 'draw' ? 'crosshair' : `${mode}-resize`;
        if (drag) {
          const [pointerX, pointerY] = point;
          const [startX, startY] = drag.start;
          const [left, top, right, bottom] = drag.original;
          if (mode === 'move') {
            const deltaX = clamp(pointerX - startX, -left, width - right);
            const deltaY = clamp(pointerY - startY, -top, height - bottom);
            box = [left + deltaX, top + deltaY, right + deltaX, bottom + deltaY];
          } else if (mode === 'draw') {
            const newLeft = Math.min(startX, pointerX, width - 1);
            const newTop = Math.min(startY, pointerY, height - 1);
            box = [newLeft, newTop, Math.max(startX, pointerX, newLeft + 1),
              Math.max(startY, pointerY, newTop + 1)];
          } else {
            box = [
              mode.includes('w') ? clamp(pointerX, 0, right - 1) : left,
              mode.includes('n') ? clamp(pointerY, 0, bottom - 1) : top,
              mode.includes('e') ? clamp(pointerX, left + 1, width) : right,
              mode.includes('s') ? clamp(pointerY, top + 1, height) : bottom,
            ];
          }
          draw();
        }
        magnify(event, point);
      };

      canvas.onpointerup = (event) => {
        if (!drag) return;
        drag = null;
        canvas.releasePointerCapture(event.pointerId);
        loupe.style.display = 'none';
        commit();
      };
      canvas.onpointercancel = () => {
        if (drag) box = drag.original;
        drag = null;
        loupe.style.display = 'none';
        draw();
      };
      canvas.onpointerleave = () => { if (!drag) loupe.style.display = 'none'; };
      canvas.onkeydown = (event) => {
        if (event.key === 'Escape' && drag) {
          box = drag.original;
          drag = null;
          loupe.style.display = 'none';
          draw();
          return;
        }
        const directions = { ArrowLeft: [-1, 0], ArrowRight: [1, 0],
          ArrowUp: [0, -1], ArrowDown: [0, 1] };
        if (!directions[event.key]) return;
        event.preventDefault();
        const step = event.shiftKey ? 10 : 1;
        const [left, top, right, bottom] = box;
        const deltaX = clamp(directions[event.key][0] * step, -left, width - right);
        const deltaY = clamp(directions[event.key][1] * step, -top, height - bottom);
        box = [left + deltaX, top + deltaY, right + deltaX, bottom + deltaY];
        draw();
        commit();
      };
      image.onload = draw;
      image.src = data.image;
      // Keep the whole frame on screen: limit its height to a share of the viewport.
      function fit() {
        const maxHeight = window.innerHeight * data.max_viewport_height;
        const fitted = Math.min(editor.clientWidth, maxHeight * width / height);
        canvas.style.width = `${Math.max(120, Math.floor(fitted))}px`;
        draw();
      }
      const observer = new ResizeObserver(fit);
      observer.observe(editor);
      window.addEventListener('resize', fit);
      fit();
      const cleanup = () => {
        observer.disconnect();
        window.removeEventListener('resize', fit);
        image.onload = null;
      };
      instances.set(parentElement, cleanup);
      return cleanup;
    }
    """,
)


def _roi_from_edges(edges: list[int], width: int, height: int) -> Roi:
    left, top, right, bottom = (int(value) for value in edges)
    left, right = sorted((max(0, min(left, width)), max(0, min(right, width))))
    top, bottom = sorted((max(0, min(top, height)), max(0, min(bottom, height))))
    left, top = min(left, width - 1), min(top, height - 1)
    return Roi(left, top, max(1, right - left), max(1, bottom - top))


@st.cache_data(show_spinner=False, max_entries=16)
def _frame_data_url(frame: np.ndarray) -> str:
    success, encoded = cv.imencode(".png", frame)
    if not success:
        raise ValueError("Could not encode the reference frame.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def _state_key(frame: np.ndarray, key: str) -> str:
    height, width = frame.shape[:2]
    return f"{key}_{width}x{height}"


def image_roi_selector(
    frame: np.ndarray,
    default: Roi,
    *,
    key: str,
    color: str,
    label: str,
    max_viewport_height: float = 0.72,
) -> Roi:
    """Draw ``frame`` with an editable rectangle; return the current selection."""
    height, width = frame.shape[:2]
    state_key = _state_key(frame, key)
    current = st.session_state.get(f"{state_key}_selection", default)
    revision = st.session_state.get(f"{state_key}_revision", 0)
    component_key = f"{state_key}_{revision}"
    component_state = st.session_state.get(component_key, {})
    if component_state.get("roi") is not None:
        current = _roi_from_edges(component_state["roi"], width, height)
    result = _SELECTOR(
        key=component_key,
        data={
            "image": _frame_data_url(frame),
            "width": width,
            "height": height,
            "roi": [current.x, current.y, current.x + current.width, current.y + current.height],
            "color": color,
            "label": label,
            "max_viewport_height": max_viewport_height,
        },
        on_roi_change=lambda: None,
    )
    if result.roi is not None:
        current = _roi_from_edges(result.roi, width, height)
    st.session_state[f"{state_key}_selection"] = current
    return current


def roi_coordinates_popover(frame: np.ndarray, roi: Roi, *, key: str) -> None:
    """Popover for typing exact selection coordinates for ``image_roi_selector(key=key)``."""
    height, width = frame.shape[:2]
    state_key = _state_key(frame, key)
    revision = st.session_state.get(f"{state_key}_revision", 0)
    with (
        st.popover("Exact coordinates", icon=":material/my_location:", width="stretch"),
        st.form(f"{state_key}_coordinates_{revision}_{roi.as_tuple()}", border=False),
    ):
        left_col, top_col = st.columns(2)
        left = left_col.number_input("X (px)", 0, width - 1, roi.x)
        top = top_col.number_input("Y (px)", 0, height - 1, roi.y)
        width_col, height_col = st.columns(2)
        box_width = width_col.number_input("Width (px)", 1, width, roi.width)
        box_height = height_col.number_input("Height (px)", 1, height, roi.height)
        if st.form_submit_button(
            "Apply coordinates", icon=":material/check:", type="primary", width="stretch"
        ):
            st.session_state[f"{state_key}_selection"] = _roi_from_edges(
                [left, top, left + box_width, top + box_height], width, height
            )
            st.session_state[f"{state_key}_revision"] = revision + 1
            st.rerun()
