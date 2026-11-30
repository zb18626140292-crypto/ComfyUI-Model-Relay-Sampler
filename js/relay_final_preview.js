import { app } from "../../scripts/app.js";

const SAMPLERS = new Set(["ModelRelaySamplerDualPercent", "ModelRelaySamplerDualSNR", "ModelRelaySamplerDualSteps"]);

function clearFinalThumbnail(node) {
    if (!SAMPLERS.has(node?.comfyClass || node?.type)) return;
    const output = app.nodeOutputs[node.id];
    if (output && Object.hasOwn(output, "images")) {
        const remaining = { ...output };
        delete remaining.images;
        app.nodeOutputs[node.id] = remaining;
    }
    delete node.images;
}

// Automatic final-image return is disabled. Keep only cleanup of old UI data.
app.registerExtension({
    name: "ModelRelaySampler.FinalPreview",
    nodeCreated(node) {
        clearFinalThumbnail(node);
    },
    loadedGraphNode(node) {
        clearFinalThumbnail(node);
    },
    onNodeOutputsUpdated(outputs) {
        for (const id of Object.keys(outputs || {})) {
            clearFinalThumbnail(app.graph?.getNodeById(id));
        }
    },
});
