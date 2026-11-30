import { app } from "../../scripts/app.js";

const SCHEDULE_NODE = "ModelRelaySamplerDualSchedule";
const NODE_TYPES = new Set([
    "ModelRelaySamplerDualPercent",
    "ModelRelaySamplerDualSNR",
    "ModelRelaySamplerDualSteps",
    SCHEDULE_NODE,
    "QwenImage21DualPercentSampler",
    "QwenImage21DualSNRSampler",
]);
const originalOrders = new WeakMap();

function rememberOrder(node) {
    if (!originalOrders.has(node)) {
        originalOrders.set(node, (node.widgets || []).map((widget) => widget.name));
    }
    return originalOrders.get(node);
}

function restoreOriginalOrder(node) {
    const order = rememberOrder(node);
    const widgets = node.widgets || [];
    const byName = new Map(widgets.map((widget) => [widget.name, widget]));
    const ordered = order.flatMap((name) => byName.has(name) ? [byName.get(name)] : []);
    const known = new Set(order);
    ordered.push(...widgets.filter((widget) => !known.has(widget.name)));
    widgets.splice(0, widgets.length, ...ordered);
}

function moveWidgetBefore(widgets, name, beforeName) {
    const from = widgets.findIndex((widget) => widget.name === name);
    const to = widgets.findIndex((widget) => widget.name === beforeName);
    if (to >= 0 && from > to) {
        const [widget] = widgets.splice(from, 1);
        widgets.splice(to, 0, widget);
    }
}

function applyLayout(node, nodeName) {
    if (!Array.isArray(node.widgets)) return;
    rememberOrder(node);
    if (nodeName === SCHEDULE_NODE) {
        moveWidgetBefore(node.widgets, "stage_one_run_steps", "stage_one_cfg");
        moveWidgetBefore(node.widgets, "stage_one_total_steps", "stage_one_cfg");
        moveWidgetBefore(node.widgets, "stage_two_start_at_step", "stage_two_cfg");
        moveWidgetBefore(node.widgets, "stage_two_total_steps", "stage_two_cfg");
    } else {
        for (const stage of ["stage_one", "stage_two"]) {
            moveWidgetBefore(node.widgets, `${stage}_steps`, `${stage}_cfg`);
        }
        const mode = node.widgets.find((widget) => widget.name === "redraw_mode");
        if (mode) {
            mode.hidden = true;
            mode.options = { ...(mode.options || {}), hidden: true };
        }
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ModelRelaySampler.WidgetLayout",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const nodeName = nodeData?.name;
        if (!NODE_TYPES.has(nodeName) || nodeType.prototype.__relayWidgetLayout) return;
        Object.defineProperty(nodeType.prototype, "__relayWidgetLayout", { value: true });

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            applyLayout(this, nodeName);
            return result;
        };

        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function () {
            // Keep old positional workflows in backend order while restoring.
            restoreOriginalOrder(this);
            try {
                return configure?.apply(this, arguments);
            } finally {
                applyLayout(this, nodeName);
            }
        };

        const onSerialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            const result = onSerialize?.apply(this, arguments);
            if (Array.isArray(info?.widgets_values)) {
                const widgets = (this.widgets || []).filter((widget) => widget.serialize !== false);
                const values = new Map(widgets.map((widget, index) => [widget.name, info.widgets_values[index]]));
                const order = rememberOrder(this);
                const names = [...order.filter((name) => values.has(name)),
                    ...widgets.map((widget) => widget.name).filter((name) => !order.includes(name))];
                info.widgets_values = names.map((name) => values.get(name));
                info.widgets_values_named = Object.fromEntries(values);
            }
            return result;
        };
    },
});
