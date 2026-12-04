"""Right-click menu for Plotly charts rendered with ``st.plotly_chart``.

Streamlit's Plotly element reports left-click selections only, so this small
invisible component listens for ``contextmenu`` on the chart identified by its
widget key, converts the cursor position to a frame using the chart's x axis,
and shows a menu whose choice is sent back to Python as a trigger.
"""

from __future__ import annotations

from typing import Required, TypedDict

import streamlit as st

from bwave.ui import palette


class MenuItem(TypedDict, total=False):
    action: Required[str]
    # ``{frame}`` and ``{time}`` are replaced with the clicked frame and its time in seconds;
    # ``{start}`` and ``{end}`` with the first and last frame fully in view.
    label: Required[str]
    # Only offer the item when the chart is zoomed in to part of the recording.
    requires_zoom: bool


_MENU = st.components.v2.component(
    "bwave_chart_context_menu",
    html="<span hidden></span>",
    js="""
    const state = (window.__bwaveContextMenu ??= {});

    function hide() {
      state.menu?.remove();
      state.menu = null;
    }

    function show(clientX, clientY, frame, view) {
      hide();
      const { data, send } = state;
      const time = data.fps > 0 ? (frame / data.fps).toFixed(2) : '';
      const menu = document.createElement('div');
      menu.setAttribute('role', 'menu');
      Object.assign(menu.style, {
        position: 'fixed', zIndex: 100000, minWidth: '220px', padding: '4px',
        background: data.colors.background, color: data.colors.text,
        border: `1px solid ${data.colors.border}`, borderRadius: '8px',
        boxShadow: '0 8px 24px #000a', font: '14px "Source Sans Pro", sans-serif',
      });
      for (const item of data.items) {
        if (item.requires_zoom && !view) continue;
        const button = document.createElement('button');
        button.type = 'button';
        button.setAttribute('role', 'menuitem');
        button.textContent = item.label
          .replace('{frame}', frame).replace('{time}', time)
          .replace('{start}', view?.start ?? '').replace('{end}', view?.end ?? '');
        Object.assign(button.style, {
          display: 'block', width: '100%', textAlign: 'left', padding: '7px 12px',
          border: 'none', borderRadius: '6px', background: 'transparent',
          color: 'inherit', font: 'inherit', cursor: 'pointer',
        });
        const highlight = (color) => () => { button.style.background = color; };
        button.onmouseenter = button.onfocus = highlight(data.colors.hover);
        button.onmouseleave = button.onblur = highlight('transparent');
        button.onclick = () => {
          hide();
          send('action', { action: item.action, frame, start: view?.start, end: view?.end });
        };
        menu.append(button);
      }
      document.body.append(menu);
      const { width, height } = menu.getBoundingClientRect();
      menu.style.left = `${Math.min(clientX, window.innerWidth - width - 8)}px`;
      menu.style.top = `${Math.min(clientY, window.innerHeight - height - 8)}px`;
      state.menu = menu;
      menu.querySelector('button')?.focus({ preventScroll: true });
    }

    function toFrame(x) {
      const { fps, n_frames } = state.data;
      return Math.max(0, Math.min(n_frames - 1, fps > 0 ? x * fps : x));
    }

    // Frames fully inside the visible x range, or null when the whole recording shows.
    function visibleFrames(xaxis) {
      const [low, high] = xaxis.range.map(Number);
      const start = Math.ceil(toFrame(Math.min(low, high)) - 1e-6);
      const end = Math.floor(toFrame(Math.max(low, high)) + 1e-6);
      if (end < start || (start <= 0 && end >= state.data.n_frames - 1)) return null;
      return { start, end };
    }

    function onContextMenu(event) {
      const data = state.data;
      if (!data) return;
      const chart = event.target.closest?.(`.st-key-${data.chart_key} .js-plotly-plot`);
      const xaxis = chart?._fullLayout?.xaxis;
      if (!xaxis) return;
      const offset = event.clientX - chart.getBoundingClientRect().left - xaxis._offset;
      if (offset < 0 || offset > xaxis._length) return;
      event.preventDefault();
      const frame = Math.round(toFrame(xaxis.p2c(offset)));
      show(event.clientX, event.clientY, frame, visibleFrames(xaxis));
    }

    function onPointerDown(event) {
      if (state.menu && !state.menu.contains(event.target)) hide();
    }

    function onKeyDown(event) {
      if (event.key === 'Escape') hide();
    }

    export default function ({ data, setTriggerValue }) {
      state.data = data;
      state.send = setTriggerValue;
      // Replace listeners left by an earlier version of this script (e.g. after a code
      // change) so the page always runs the current handlers.
      const handlers = { onContextMenu, onPointerDown, onKeyDown, hide };
      if (state.handlers?.onContextMenu !== onContextMenu) {
        uninstall();
        state.handlers = handlers;
        document.addEventListener('contextmenu', onContextMenu, true);
        document.addEventListener('pointerdown', onPointerDown, true);
        document.addEventListener('keydown', onKeyDown, true);
        window.addEventListener('scroll', hide, true);
      }
      return () => {
        if (state.handlers === handlers) uninstall();
      };
    }

    function uninstall() {
      const old = state.handlers;
      if (!old) return;
      old.hide();
      document.removeEventListener('contextmenu', old.onContextMenu, true);
      document.removeEventListener('pointerdown', old.onPointerDown, true);
      document.removeEventListener('keydown', old.onKeyDown, true);
      window.removeEventListener('scroll', old.hide, true);
      state.handlers = null;
    }
    """,
)


def chart_context_menu(
    chart_key: str, *, fps: float, n_frames: int, items: list[MenuItem], key: str
) -> dict | None:
    """Attach a right-click menu to ``st.plotly_chart(..., key=chart_key)``.

    Returns ``{"action", "frame", "start", "end"}`` on the rerun after a menu choice,
    else None; ``start``/``end`` (inclusive frames in view) are set only when zoomed in.
    The chart's x axis must be time in seconds (``fps > 0``) or the frame index.
    """
    result = _MENU(
        key=key,
        data={
            "chart_key": chart_key,
            "fps": fps,
            "n_frames": n_frames,
            "items": items,
            "colors": {
                "background": "#1a222c",
                "border": "#2b3644",
                "text": "#e6edf3",
                "hover": "rgba({}, {}, {}, 0.25)".format(*palette.hex_to_rgb("#0f8f82")),
            },
        },
        height=0,
        on_action_change=lambda: None,
    )
    return result.action
