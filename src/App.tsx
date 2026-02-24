import { useEffect, useRef, useState } from "react";
// @ts-ignore
import { startTraining } from "./model/nn.js";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';

type SliderSpec = {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
};

function SliderRow({ items, onChange }: { items: SliderSpec[]; onChange: (key: string, value: number) => void; }) {
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
        gap: 50,
        //width: "98%",
        flex: 1,
        padding: "12px 16px",
        background: "rgba(255,255,255,0.04)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 14,
      }}
    >
      {items.map((s) => (
        <div key={s.key} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", gap: 10, paddingLeft: 3 }}>
            <span style={{ color: "rgba(255,255,255,0.85)", fontSize: 16 }}>{s.label}</span>
            <span style={{ color: "rgba(255,255,255,0.6)", fontSize: 16 }}>{s.value}</span>
          </div>

          <input
            type="range"
            min={s.min}
            max={s.max}
            step={s.step}
            value={s.value}
            onChange={(e) => onChange(s.key, Number(e.target.value))}
            style={{ width: "100%", accentColor: "#cd5ffc" }}
          />
        </div>
      ))}
    </div>
  );
}

function SquarePanel({
  title,
  subtitle,
  children,
  height = 220,
}: {
  title?: string;
  subtitle?: string;
  children?: React.ReactNode;
  height?: number;
}) {
  return (
    <div
      style={{
        background: "rgba(255,255,255,0.035)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 16,
        padding: 12,
        display: "flex",
        flexDirection: "column",
        gap: 10,
      }}
    >
      {(title || subtitle) && (
        <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
          {title && (
            <div style={{ color: "rgba(255,255,255,0.9)", fontSize: 18, fontWeight: 600 }}>
              {title}
            </div>
          )}
          {subtitle && (
            <div style={{ color: "rgba(255,255,255,0.6)", fontSize: 14 }}>{subtitle}</div>
          )}
        </div>
      )}

      <div
        style={{
          width: "100%",
          aspectRatio: "1 / 1",
          height,
          maxHeight: height,
          borderRadius: 14,
          border: "1px solid rgba(255,255,255,0.08)",
          background:
            "linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.015))",
          position: "relative",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            position: "absolute",
            inset: 0,
            backgroundImage:
              "linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px)",
            backgroundSize: "24px 24px",
            opacity: 0.25,
            pointerEvents: "none",
          }}
        />
        <div style={{ position: "absolute", inset: 0, padding: 12 }}>{children}</div>
      </div>
    </div>
  );
}

type ToolMode = "draw" | "erase";

function DrawCanvas({
  size = 240,
  brushSize = 18,
}: {
  size?: number;
  brushSize?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const lastPosRef = useRef<{ x: number; y: number } | null>(null);

  const [mode, setMode] = useState<ToolMode>("draw");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    canvas.width = size;
    canvas.height = size;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();

    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  }, [size]);

  function getCanvasPoint(e: PointerEvent) {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();

    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;

    return { x, y };
  }

  function strokeLine(from: { x: number; y: number }, to: { x: number; y: number }) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (mode === "draw") {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "white";
    } else {
      // Erase: remove pixels (reveals black background)
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
    }

    ctx.lineWidth = brushSize;

    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
  }

  function onPointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas) return;

    canvas.setPointerCapture(e.pointerId);

    drawingRef.current = true;
    const p = getCanvasPoint(e.nativeEvent);
    lastPosRef.current = p;

    strokeLine(p, p);
  }

  function onPointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return;
    const last = lastPosRef.current;
    if (!last) return;

    const p = getCanvasPoint(e.nativeEvent);
    strokeLine(last, p);
    lastPosRef.current = p;
  }

  function stopDrawing(e: React.PointerEvent<HTMLCanvasElement>) {
    drawingRef.current = false;
    lastPosRef.current = null;

    const canvas = canvasRef.current;
    if (canvas) {
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch {
      }
    }
  }

  function clearCanvas() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10, height: "100%" }}>
      <div
        style={{
          width: "100%",
          aspectRatio: "1 / 1",
          borderRadius: 12,
          overflow: "hidden",
          border: "1px solid rgba(255,255,255,0.10)",
          background: "black",
        }}
      >
        <canvas
          ref={canvasRef}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={stopDrawing}
          onPointerCancel={stopDrawing}
          onPointerLeave={stopDrawing}
          style={{
            width: "100%",
            height: "100%",
            display: "block",
            touchAction: "none", // important for touch drawing
            cursor: mode === "erase" ? "crosshair" : "crosshair",
          }}
        />
      </div>

      <div style={{ display: "flex", gap: 8, alignItems: "center", justifyContent: "center", flexWrap: "wrap" }}>
        <button
          onClick={() => setMode("draw")}
          style={{
            padding: "6px 10px",
            borderRadius: 10,
            border: "1px solid rgba(255,255,255,0.12)",
            background: mode === "draw" ? "rgba(122,162,255,0.25)" : "rgba(255,255,255,0.06)",
            color: "rgba(255,255,255,0.9)",
            cursor: "pointer",
          }}
        >
          Draw
        </button>

        <button
          onClick={() => setMode("erase")}
          style={{
            padding: "6px 10px",
            borderRadius: 10,
            border: "1px solid rgba(255,255,255,0.12)",
            background: mode === "erase" ? "rgba(255,140,140,0.22)" : "rgba(255,255,255,0.06)",
            color: "rgba(255,255,255,0.9)",
            cursor: "pointer",
          }}
        >
          Erase
        </button>

        <button
          onClick={clearCanvas}
          style={{
            padding: "6px 10px",
            borderRadius: 10,
            border: "1px solid rgba(255,255,255,0.12)",
            background: "rgba(255,255,255,0.06)",
            color: "rgba(255,255,255,0.9)",
            cursor: "pointer",
          }}
        >
          Clear
        </button>
      </div>
    </div>
  );
}

type DatasetKey = "mnist" | "fashion-mnist";

function DatasetTile({
  label,
  imageSrc,
  selected,
  onClick,
}: {
  label: string;
  imageSrc: string;
  selected: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      style={{
        position: "relative",
        width: "100%",
        aspectRatio: "1 / 1",
        borderRadius: 14,
        overflow: "hidden",
        cursor: "pointer",
        border: selected
          ? "2px solid #cd5ffc"
          : "1px solid rgba(255,255,255,0.12)",
        padding: 0,
        background: "black",
      }}
    >
      {/* Image */}
      <img
        src={imageSrc}
        alt={label}
        style={{
          width: "100%",
          height: "100%",
          objectFit: "cover",
          objectPosition: "center",
          filter: selected ? "brightness(0.85)" : "brightness(0.65)",
          transition: "0.2s ease",
        }}
      />

      {/* Dark overlay for readability */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          background: selected
            ? "rgba(0,0,0,0.35)"
            : "rgba(0,0,0,0.5)",
        }}
      />

      {/* Centered label */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "white",
          fontWeight: 700,
          fontSize: 14,
          letterSpacing: 0.5,
          textAlign: "center",
          padding: 10,
        }}
      >
        {label}
      </div>
    </button>
  );
}

function ActivationGrid({
  title,
  count = 24,
  columns = 3,
}: {
  title: string;
  count?: number;
  columns?: number;
}) {
  const rows = Math.ceil(count / columns);

  return (
    <div
      style={{
        background: "rgba(255,255,255,0.035)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 16,
        padding: 12,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        minWidth: 200,
      }}
    >
      <div style={{ color: "rgba(255,255,255,0.9)", fontSize: 16, fontWeight: 600 }}>
        {title}
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: `repeat(${columns}, 1fr)`,
          gap: 10,
          alignContent: "center",
          justifyContent: "center",
          padding: 5
        }}
      >
        {Array.from({ length: rows * columns }).map((_, i) => {
          const active = i < count;
          return (
            <div
              key={i}
              style={{
                width: "100%",
                aspectRatio: "1 / 1",
                borderRadius: 8,
                border: "1px solid rgba(255,255,255,0.10)",
                background: active
                  ? "rgba(255,255,255,0.05)"
                  : "rgba(255,255,255,0.02)",
                opacity: active ? 1 : 0.25,
              }}
              title={active ? `Filter ${i + 1}` : ""}
            />
          );
        })}
      </div>
    </div>
  );
}

function clamp01(x: number) {
  return Math.max(0, Math.min(1, x));
}

function FCGrid({
  title,
  neuronCount,
  values,
  rowsPerColumn = 32,
  cellSize = 12,
  columnGap = 8,
  rowGap = 2,
}: {
  title: string;
  neuronCount: number;
  values?: number[];
  rowsPerColumn?: number;
  cellSize?: number;
  columnGap?: number;
  rowGap?: number;
}) {
  const cols = Math.ceil(neuronCount / rowsPerColumn);

  const displayValues =
    values && values.length >= neuronCount
      ? values.slice(0, neuronCount)
      : Array.from({ length: neuronCount }, () => 0.15);

  return (
    <div
      style={{
        background: "rgba(255,255,255,0.035)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 14,
        padding: 10,
        width: "fit-content",
        maxWidth: "100%",
      }}
    >
      <div
        style={{
          color: "rgba(255,255,255,0.9)",
          fontSize: 12,
          fontWeight: 600,
          marginBottom: 8,
          whiteSpace: "nowrap",
        }}
      >
        {title}
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: `repeat(${cols}, ${cellSize}px)`,
          gridAutoRows: `${cellSize}px`,
          columnGap,
          rowGap,
          padding: 6,
          justifyContent: "center"
        }}
      >
        {displayValues.map((v, i) => {
          const a = clamp01(v);
          const shade = Math.round(a * 255);
          const bg = `rgb(${shade},${shade},${shade})`;

          const col = Math.floor(i / rowsPerColumn);
          const row = i % rowsPerColumn;

          return (
            <div
              key={i}
              style={{
                gridColumn: col + 1,
                gridRow: row + 1,
                width: cellSize,
                height: cellSize,
                background: bg,
                borderRadius: 1,
              }}
              title={`Neuron ${i + 1}: ${a.toFixed(3)}`}
            />
          );
        })}
      </div>
    </div>
  );
}

export default function App() {
  const [training, setTraining] = useState(false);
  const [trainLossData, setTrainLossData] = useState<{batch: number, loss: number}[]>([]);
  const [valLossData, setValLossData] = useState<{epoch: number, loss: number}[]>([]);

  async function handleTrain() {
    setTraining(true);
    setTrainLossData([]);
    setValLossData([]);
    await startTraining(
      (batch: number, loss: number) => {
        setTrainLossData(prev => [...prev, { batch, loss }]);
      },
      (epoch: number, loss: number) => {
        setValLossData(prev => [...prev, { epoch, loss }]);
      }
    );
    setTraining(false);
  }

  const [sliders, setSliders] = useState<SliderSpec[]>(
    [
      { key: "stride", label: "Stride", min: 1, max: 5, step: 1, value: 1 },
      { key: "padding", label: "Padding", min: 0, max: 4, step: 1, value: 1 },
      { key: "kernel", label: "Kernel Size", min: 2, max: 7, step: 1, value: 3 },
      { key: "filters1", label: "Conv. 1 Number of Filters", min: 8, max: 32, step: 8, value: 16 },
      { key: "filters2", label: "Conv. 2 Number of Filters", min: 8, max: 32, step: 4, value: 16 },
    ],
  );
  // const filters1 = sliders.find(s => s.key === "filters1")!.value;
  // const filters2 = sliders.find(s => s.key === "filters2")!.value;

  const [dataset, setDataset] = useState<DatasetKey>("mnist");
  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#111317",
        color: "white",
        fontFamily:
          'ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji"',
      }}
    >
      <div
        style={{
          margin: "0 auto",
          padding: "28px 18px 24px",
          display: "flex",
          flexDirection: "column",
          gap: 18,
        }}
      >
        {/* Title */}
        <div style={{ textAlign: "center", marginTop: 6 }}>
          <div style={{ fontSize: 50, fontWeight: 800, letterSpacing: 0.5 }}>
            CNN Visualizer
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          {/* Train button */}
          <button
            onClick={handleTrain}
            disabled={training}
            style={{
              width: 44,
              height: 44,
              padding: "10px 24px",
              background: training ? "rgba(205,95,252,0.4)" : "#cd5ffc",
              color: "white",
              border: "none",
              borderRadius: 15,
              fontSize: 30,
              cursor: training ? "not-allowed" : "pointer",
              flexShrink: 0, 
              position: "relative",
            }}
          >
            <span style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 18,
              lineHeight: 1,
            }}>
            {training ? "⏸︎" : "▶︎"}
            </span>
          </button>
          {/* Hyperparameters */}
          <SliderRow
            items={sliders}
            onChange={(key, newValue) => {
              setSliders(prev =>
                prev.map(s =>
                  s.key === key ? { ...s, value: newValue } : s
                )
              );
            }}
          />
        </div>

        {/* Main layout: 15 / 50 / 35 */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "15fr 45fr 40fr",
            gap: 16,
            alignItems: "start",
          }}
        >
          {/* Left column (2 rows) */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <SquarePanel title="Custom Input" subtitle="Draw your own input and see where it lands on the embedding space." height={300}>
              <DrawCanvas size={240} brushSize={18} />
            </SquarePanel>

            <SquarePanel title="Dataset" subtitle="Choose a dataset to train your CNN on." height={160}>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 1fr",
                  gap: 12,
                  width: "100%",
                  height: "100%",
                }}
              >
                <DatasetTile
                  label="MNIST"
                  imageSrc="/mnist.png"
                  selected={dataset === "mnist"}
                  onClick={() => setDataset("mnist")}
                />

                <DatasetTile
                  label="Fashion-MNIST"
                  imageSrc="/fashion_mnist.png"
                  selected={dataset === "fashion-mnist"}
                  onClick={() => setDataset("fashion-mnist")}
                />
              </div>
            </SquarePanel>
          </div>

          {/* Middle column: layer subcolumns */}
          <div
            style={{
              background: "rgba(255,255,255,0.02)",
              border: "1px solid rgba(255,255,255,0.06)",
              borderRadius: 16,
              padding: 12,
            }}
          >
            <div
              style={{
                color: "rgba(255,255,255,0.85)",
                fontSize: 18,
                fontWeight: 700,
                marginBottom: 10,
              }}
            >
              Activation Maps of Convolutional Layers
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(2, minmax(200px, 1fr)) min-content",
                gap: 12,
                overflowX: "auto",
                paddingBottom: 4,
                alignItems: "start",
              }}
            >
              <ActivationGrid title="Conv Layer 1" count={32} columns={4} />
              <ActivationGrid title="Conv Layer 2" count={16} columns={4} />

              <div
                style={{
                  display: "flex",
                  flexDirection: "row",
                  gap: 8,
                  alignItems: "flex-start",
                }}
              >
                <FCGrid title="FC Layer 1" neuronCount={64} />
                <FCGrid title="FC Layer 2" neuronCount={10} rowsPerColumn={10} />
              </div>
            </div>
          </div>

          {/* Right column: UMAP big square */}
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <SquarePanel title="Latent Space Projection" subtitle="Projection of the test-set onto a 2 dimensional plane for visualizing the latent space. Colors indicate the label of points. Some representative samples from cluster borders are shown in image format to clarify the spread of data and create a visual flow between neighbor groupings." height={400}>
              
            </SquarePanel>
            {/* Loss graphs */}
            <div style={{
              background: "rgba(255,255,255,0.035)",
              border: "1px solid rgba(255,255,255,0.08)",
              borderRadius: 16,
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}>
              <div style={{ color: "rgba(255,255,255,0.9)", fontSize: 14, fontWeight: 600 }}>
                Training Loss
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={trainLossData}>
                  <XAxis
                    dataKey="batch"
                    label={{ value: "Batch", position: "insideBottom", offset: -2, fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                    tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                  />
                  <YAxis
                    label={{ value: "Loss", angle: -90, position: "insideLeft", fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                    tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                  />
                  <Tooltip
                    contentStyle={{ background: "#1e2025", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
                    labelStyle={{ color: "rgba(255,255,255,0.6)", fontSize: 12 }}
                    labelFormatter={(val) => `Batch ${val}`}
                    formatter={(val) => [typeof val === "number" ? val.toFixed(4) : "", "Loss"]}
                  />
                  <Line type="monotone" dataKey="loss" stroke="#cd5ffc" dot={false} strokeWidth={1.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div style={{
              background: "rgba(255,255,255,0.035)",
              border: "1px solid rgba(255,255,255,0.08)",
              borderRadius: 16,
              padding: 12,
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}>
              <div style={{ color: "rgba(255,255,255,0.9)", fontSize: 14, fontWeight: 600 }}>
                Validation Loss
              </div>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={valLossData}>
                  <XAxis
                    dataKey="epoch"
                    label={{ value: "Epoch", position: "insideBottom", offset: -2, fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                    tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                  />
                  <YAxis
                    label={{ value: "Loss", angle: -90, position: "insideLeft", fill: "rgba(255,255,255,0.5)", fontSize: 11 }}
                    tick={{ fill: "rgba(255,255,255,0.5)", fontSize: 10 }}
                  />
                  <Tooltip
                    contentStyle={{ background: "#1e2025", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8 }}
                    labelStyle={{ color: "rgba(255,255,255,0.6)", fontSize: 12 }}
                    labelFormatter={(val) => `Epoch ${val}`}
                    formatter={(val) => [typeof val === "number" ? val.toFixed(4) : "", "Loss"]}
                  />
                  <Line type="monotone" dataKey="loss" stroke="#cd5ffc" dot={false} strokeWidth={1.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
