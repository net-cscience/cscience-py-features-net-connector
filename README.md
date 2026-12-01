# cscience-py-features-net-connector

Python.NET wrappers for the CScience Python features.

## YOLOE object detection

Install the locked dependencies with `uv sync --locked` and import `cscience.features.net_connector.yoloe_connector.yoloe_connector` from the host. The example assumes Python.NET is initialized and the connector environment is on its Python path.

```csharp
using Python.Runtime;
using System.Text.Json;

using (Py.GIL())
{
    using var yoloe = Py.Import("cscience.features.net_connector.yoloe_connector.yoloe_connector");
    using var options = new PyDict();
    using var folder = new PyString(templateFolder);
    using var name = new PyString("mvk");
    using var mode = new PyString("use-embedding-if-exists");
    options.SetItem("template_folder", folder);
    options.SetItem("template_name", name);
    options.SetItem("embedding_mode", mode);

    using var flag = false.ToPython();
    using var initialized = yoloe.InvokeMethod("initialize_once", [PyObject.None, flag, flag, options]);

    using var first = File.ReadAllBytes("frame-1.jpg").ToPython();
    using var second = File.ReadAllBytes("frame-2.png").ToPython();
    using var prediction = yoloe.InvokeMethod("classify_image", [first]);
    using var imageResult = JsonDocument.Parse(prediction.As<string>());

    using var frames = new PyList();
    frames.Append(first);
    frames.Append(second);
    using var predictions = yoloe.InvokeMethod("classify_image_batch", [frames]);
    using var imageResults = JsonDocument.Parse(predictions.As<string>());
}
```

`classify_image` accepts encoded image bytes and returns a JSON object. Each `xyxy` gives the left, top, right and bottom coordinates in original image pixels, measured from the top left.

```json
{"width":640,"height":480,"detections":[{"label":"fish","confidence":0.93,"xyxy":[41,88,139,202]}]}
```

`classify_image_batch` accepts images of different sizes and returns a JSON array in input order. Images without matches have an empty `detections` array. An empty batch returns `[]`. The active settings and the core service description are available as JSON through `get_feature_info()` and `get_service_info()`.

### Initialization

`initialize_once(config_path=None, unified_config=False, use_file_config=False, overrides=None)` takes a Python dictionary of YOLOE settings. Repeated calls with identical settings reuse the detector. A conflicting call raises `ValueError`. For example, the settings above select `templates-mvk.json` and `mvk.npz` inside `template_folder`.

| Embedding mode | Behavior on first initialization |
|---|---|
| `create-new-embedding` | Build the prompts and replace the NPZ. |
| `use-embedding` | Load the NPZ. A missing archive raises `FileNotFoundError`. |
| `use-embedding-if-exists` | Load the NPZ if present. Otherwise warn, build and save it. |

Additional overrides include `model_name`, `confidence`, `batch_size`, and `preferred_device`. With `use_file_config=True`, supply an existing configuration directory. The core config then uses per-feature or unified storage according to `unified_config`. Initialization takes its values from defaults and overrides and leaves config JSON loading and persistence separate from the prompt archive policy.

Run `uv run pytest tests/test_yoloe_connector.py` to test the bridge. Set `YOLOE_TEST_CHECKPOINT` to a local prompt-capable YOLOE checkpoint to include CPU inference with a visual bus template.
