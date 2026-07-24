import { useEffect, useMemo, useRef, useState } from "react";
import { Application, Container, Graphics, Sprite, Texture, } from "pixi.js";

// @ts-ignore
import { NOT_MNIST_LABELS } from "./model/notMNIST.js";

// @ts-ignore
import { FASHION_LABELS } from "./model/fashion_mnist.js";

// @ts-ignore
import { CIFAR_LABELS } from "./model/cifar10.js";

// @ts-ignore
import * as tf from '@tensorflow/tfjs';


// Type for slider specifications
export type SliderSpec = {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
};

// Store the dataset labels in a map for easy access based on the dataset key
const DATASET_LABELS = new Map<string, string[]>([
  ["mnist", null],
  ["fashion-mnist", FASHION_LABELS],
  ["cifar-10", CIFAR_LABELS],
  ["notMNIST", NOT_MNIST_LABELS]
]);

/*
Creates a single slider div

input:
- training: a boolean that determines whether the sliders are locked or not
- items: Array of SlierSpec type 
- onChange: A callback function that dictates what happens when the slider is moved

output:
- div with the slider
*/
export function SliderRow({
  training,
  items,
  onChange,
}: {
  training: boolean
  items: SliderSpec[];
  onChange: (key: string, value: number) => void;
}) {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 10,
        flex: 1,
        padding: "12px 16px",
        background: "rgba(255,255,255,0.04)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 14,
      }}
    >
      {/* Lock div */}
      <div 
        style={{
          display: "flex",
          justifyContent: "flex-end" 
        }}
      >
        <img 
          src={!training ? "/lock_closed.svg" : "/lock_open.svg"} 
          alt={!training ? "Locked" : "Unlocked"} 
          style={{ width: 20, height: 20 }} 
        />
      </div>

      {/* Sliders div */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
          gap: 50,
        }}
      >
        {items.map((s) => (
          <div 
            key={s.key} 
            style={{ 
              display: "flex", 
              flexDirection: "column", 
              gap: 8 
            }}
          >
            <div 
              style={{ 
                display: "flex", 
                justifyContent: "space-between", 
                gap: 10, 
                paddingLeft: 3 
                }}
              >
              <span 
                style={{ 
                  color: "rgba(255,255,255,0.85)", 
                  fontSize: 16, 
                  fontWeight: 400 
                }}
              >{s.label}</span>
              <span 
                style={{ 
                  color: "rgba(255,255,255,0.6)", 
                  fontSize: 16, 
                  fontWeight: 400 
                }}
              >{s.value}</span>
            </div>

            <input
              type="range"
              min={s.min}
              max={s.max}
              step={s.step}
              value={s.value}
              onChange={(e) => onChange(s.key, Number(e.target.value))}
              style={{ 
                width: "100%", 
                accentColor: "#cd5ffc" 
              }}
              disabled={!training}
            />
          </div>
        ))}
      </div>
    </div>
  );
}

/*
Creates the square panel div, the basic div for all our visualization components

input:
- title: the title of the square panel 
- subtitle: the subtitle of the square panel
- children: the div (single child) we are going to have inside the panel
- training: a boolean that determines whether the sliders are locked or not
- latentLock: a boolean to indicate the created panel was the latent space one, not requiring lock rendering
- epoch: epoch number for the case of the latent space
- height: the height of the square panel

output:
- div with a square panel element
*/
export function SquarePanel({
  title,
  subtitle,
  children,
  training,
  latentLock = false,
  epoch = 0,
  height = 220,
}: {
  title: string;
  subtitle: React.ReactNode;
  children: React.ReactNode;
  training: boolean;
  latentLock: boolean;
  epoch: number;
  height: number;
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
        <div
          style={{
            display: "flex",
            flexDirection: "row",
            alignItems: "center",
            justifyContent: "space-between",
            marginLeft: "2px",
            marginRight: "2px",
          }}
        >
          <div 
            style={{
              display: "flex",
              flexDirection: "row",
              gap: 10,
              alignItems: "center",
            }}
          >
            {title && (
              <div 
                style={{ 
                  color: "rgba(255,255,255,0.9)", 
                  fontSize: 18, 
                  fontWeight: 600 
                }}
              >
                {title}
              </div>
            )}
            {subtitle && (
              <div 
                style={{ 
                  color: "rgba(255,255,255,0.6)", 
                  fontSize: 14 
                }}
              >
                {subtitle}
              </div>
            )}
          </div>
          <div>
            {latentLock ? (
              <div
                style={{
                  fontSize: 18,
                  marginRight: 2
                }}
              >
                {epoch > 0 ? "Epoch " + epoch : "No Processed Epochs"}
              </div>
            ): (
              <img 
                src={!training ? "/lock_closed.svg" : "/lock_open.svg"} 
                alt={!training ? "Locked" : "Unlocked"} 
                style={{ width: 20, height: 20 }} 
              />
            )}
          </div>
        </div>
      )}

      <div
        style={{
          width: "100%",
          height: height,
          aspectRatio: "1 / 1",
          borderRadius: 14,
          border: "1px solid rgba(255,255,255,0.08)",
          background: "linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.015))",
          position: "relative"
        }}
      >
        <div 
          style={{
            position: "absolute",
            inset: 0,
            padding: 12
          }}
        >
          {children}
        </div>
      </div>
    </div>
  );
}

// Type created to keep track of CIFAR class selection
export type CifarKey = "airplane" | "automobile" | "bird" | "cat" | "deer" | "dog" | "frog" | "horse" | "ship" | "truck";

/* 
Creates the div that contains tiles for CIFAR-10 dataset

input:
- onExport: callback function to pass the selected CIFAR image canvas to the parent component
- setUserPoint: user drawn input projected into a latent point (or null)
- setActivationsUser: tensor of activations for the user point 
- cifarClass: the currently selected CIFAR class
- setCifarClass: callback function to update the currently selected CIFAR class
- trainingActive: boolean to indicate whether training is active or not

output:
- an interactive div with clickable tiles for the CIFAR-10 dataset samples
 */
export function CifarPanel({
  onExport,
  setUserPoint,
  setActivationsUser,
  cifarClass,
  setCifarClass,
  trainingActive,
  datasetChanged,
  setDatasetChanged
}: {
  onExport: (canvas: HTMLCanvasElement) => void;
  setUserPoint: (p: LatentPoint | null) => void;
  setActivationsUser: (tensors: tf.Tensor[]) => void;
  cifarClass: CifarKey;
  setCifarClass: (c: CifarKey) => void;
  trainingActive: boolean;
  datasetChanged: boolean;
  setDatasetChanged: (d: boolean) => void;
}) {
  // State to store the index of the currently selected image
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  
  // Set the canvas user point, activations and image index to null when the selected CIFAR class changes or when training is active
  useEffect(() => {
    setUserPoint(null);
    setActivationsUser([]);
    setSelectedIndex(null);
    setDatasetChanged(false);
  }, [trainingActive, cifarClass, datasetChanged]);

  // Function to transform the selected image to a canvas as expected by handleCanvasUpdate
  const transformToCanvas = (img: HTMLImageElement) => {
    const canvas = document.createElement("canvas");
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = img.naturalWidth || img.width  || 32;
    canvas.height = img.naturalHeight || img.height || 32;
    
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    onExport(canvas);
  };

  // Canvas and buttons div
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 15, height: "100%", alignItems: "center", justifyContent: "center" }}>
      {/* Where we create the buttons for every CIFAR-10 class */}
      <div 
        style={{ 
          display: "flex", 
          gap: 8, 
          alignItems: "center", 
          justifyContent: "center", 
          flexWrap: "wrap" 
        }}
      >
        {CIFAR_LABELS.map((label: string, i: number) => {
          let isSelected = cifarClass === label;

          if (trainingActive){
            isSelected = false;
          }

          return (
            <button
              key={i}
              disabled={trainingActive}
              onClick={() => {
                setCifarClass(label as CifarKey)
                setSelectedIndex(null);
                setActivationsUser([]);
              }}
              style={{
                padding: "6px 10px",
                borderRadius: 10,
                border: `1px solid ${isSelected ? "#cd5ffc" : "rgba(255,255,255,0.12)"}`,
                background: isSelected ? "#cd5ffc" : "rgba(255,255,255,0.06)",
                color: isSelected ? "#ffffff" : "rgba(255,255,255,0.9)",
                cursor: "pointer",
                transition: "all 0.2s ease",
                fontSize: "16px",
              }}
            >
              {label.charAt(0).toUpperCase() + label.slice(1)}
            </button>
          );
        })}
      </div>
      
      
      {/* Image placeholder updated to show the preview */}
      <div style={{
        display: "grid",
        gridTemplateRows: "1fr 1fr",
        gridTemplateColumns: "repeat(4, 1fr)",
        gap: 8,
        width: "100%",
        height: "100%",
        alignItems: "center", 
        justifyContent: "center", 
        flexWrap: "wrap" 
        }}>

        {Array.from({ length: 8 }, (_, i) => i).map((i: number) => {
          return (
            <div
              key={i} 
              style={{
              width: "56px",
              height: "56px",
              display: "flex",
              borderRadius: 10,
              border: `3px solid ${selectedIndex === i ? "#cd5ffc" : "rgba(255,255,255,0.12)"}`,
              background: selectedIndex === i ? "#cd5ffc" : "rgba(255,255,255,0.06)",
              color: selectedIndex === i ? "#ffffff" : "rgba(255,255,255,0.9)",
              cursor: "pointer",
              transition: "all 0.2s ease",
              flexDirection: "column",
              alignSelf: "center",
              overflow: "hidden",
            }}>  

              <img 
                src={`/cifar-10-samples/${cifarClass}/img_${i}.png`} 
                alt={`${cifarClass} preview`} 
                onClick={(e) => {
                  setSelectedIndex(i);
                  transformToCanvas(e.currentTarget as HTMLImageElement);
                }}
                style={{ width: "100%", height: "100%", objectFit: "cover" }} 
              />

            </div>
          );
        })}
      </div>
    </div>
  );
}

// Type created to keep track of canvas internal drawing state
export type ToolMode = "draw" | "erase";

/*
Creates the div that contains the canvas for drawing the input image,
as well as the buttons for switching between draw and erase mode, and clearing the canvas

input:
- onExport: callback function to export the state of canvas when we want to use the user drawn image
- size: the size of the canvas (width and height)
- brushsize: the size of the brush used for drawing and erasing

output:
- div with a drawing canvas and buttons for controlling the drawing mode
*/
export function DrawCanvas({
  onExport,
  setUserPoint,
  setActivationsUser,
  size = 240,
  brushSize = 18,
}: {
  onExport: (canvas: HTMLCanvasElement) => void;
  setUserPoint: (p: LatentPoint | null) => void;
  setActivationsUser: (tensors: tf.Tensor[]) => void;
  size?: number;
  brushSize?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const lastPosRef = useRef<{ x: number; y: number } | null>(null);
  const prevState = useRef<ImageData | null>(null);
  const currState = useRef<ImageData | null>(null);
  
  const [mode, setMode] = useState<ToolMode>("draw");

  // A function that initializes the canvas when the component is first rendered, making it fully black (blank) and setting lines to be rounded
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
  }, []);

  /*
  Converts pointer event (mouse) coordinates to canvas coordinates. 

  input:
  - e: the pointer event (any interaction with the mouse)

  output:
  - an object containing the x and y coordinates on the canvas corresponding to the pointer event
  */
  function getCanvasPoint(
    e: PointerEvent
  ) {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();

    // Rect has CSS pixel coordinates, whereas canvas has an internal resolution, so these operations convert from real pixels on the screen to canvas pixels 
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;

    return { x, y };
  }

  /*
  Draws a line on the canvas from one point to another.

  input:
  - from: an object containing the x and y coordinates of the starting point of the line
  - to: an object containing the x and y coordinates of the ending point of the line

  output:
  - The function does not return anything, but modifies the canvas by drawing the line
  */
  function strokeLine(
    from: { x: number; y: number }, 
    to: { x: number; y: number }
  ) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (mode === "draw") {
      // drawing with white ink on top of what was already on canvas
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "white";
    } else {
      // paints over the pixels black
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "black"; 
    }

    ctx.lineWidth = brushSize;

    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
  }

  /*
  Describes the result of clicking on the canvas. Draws a point where the user clicks and updates the last visited point on the canvas.

  input:
  - e: the pointer event (any interaction with the mouse)

  output:
  - The function does not return anything, but modifies the canvas by drawing a point where the user clicks.
  */   
  function onPointerDown(
    e: React.PointerEvent<HTMLCanvasElement>
  ) {
    const canvas = canvasRef.current;
    if (!canvas) return;

    // keep tracking the pointer if it goes outside the canvas so that the drawing doesn't get interrupted if the user accidentally moves the mouse outside the canvas
    canvas.setPointerCapture(e.pointerId);

    drawingRef.current = true;
    const p = getCanvasPoint(e.nativeEvent);
    lastPosRef.current = p;

    strokeLine(p, p);
  }

  /*
  Describes the behavior of dragging the mouse on the canvas when clicked.
  Draws a line from the last position to the current position of the pointer.

  input:
  - e: the pointer event (any interaction with the mouse)

  output:
  - The function does not return anything, but modifies the canvas with user mouse dragging movements.
  */
  function onPointerMove(
    e: React.PointerEvent<HTMLCanvasElement>
  ) {
    if (!drawingRef.current) return;
    const last = lastPosRef.current;
    if (!last) return;

    const p = getCanvasPoint(e.nativeEvent);
    strokeLine(last, p);
    lastPosRef.current = p;
  }
  
  // Function to compare two arrays by value
  function arraysEqual(
    a: Uint8ClampedArray, 
    b: Uint8ClampedArray
  ){
    if (a.length !== b.length) {
      return false;
    }
    return a.every((val, i) => val === b[i]);
  };
  
  /*
  Stops the drawing action.

  input:
  - e: the pointer event (any interaction with the mouse)

  output:
  - Does not return anything, but stops canvas modification.
  */
  function stopDrawing(
    e: React.PointerEvent<HTMLCanvasElement>
  ) {
    drawingRef.current = false;
    lastPosRef.current = null;

    const canvas = canvasRef.current;
    if (!canvas) return;
    
    // Record the current state of the canvas
    currState.current = canvas.getContext("2d")?.getImageData(0, 0, canvas.width, canvas.height) ?? null;
    
    // This statement is True when user draws for the first time
    if (prevState.current === null && currState.current) {
      onExport(canvas);
    } else if (prevState.current && currState.current && !arraysEqual(prevState.current.data, currState.current.data)) {
      onExport(canvas);
    }
    prevState.current = currState.current;
    canvas.releasePointerCapture(e.pointerId);
  }

  /*
  Clears the canvas by filling it with a black rectangle.

  output:
  - Does not return anything, but modifies the canvas by clearing it.
  */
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

    // Update the previous state to the cleared canvas
    prevState.current = ctx.getImageData(0, 0, canvas.width, canvas.height);
    
    // Set the user point from canvas to null to remove its embedding from the pixi app
    setUserPoint(null);
    setActivationsUser([]);
  }

  // Canvas and buttons div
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
        {/* Where we create the canvas and set internal interactions based on mouse events */}
        <canvas
          ref={canvasRef}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={stopDrawing}
          onPointerCancel={stopDrawing}
          style={{
            width: "100%",
            height: "100%",
            display: "block",
            touchAction: "none",
            cursor: mode === "draw" ? 'url("/paintbrush.svg") 0 32, auto' : 'url("/eraser.svg") 8 32, auto',
          }}
        />
      </div>

      {/* Where we create the buttons and click interactions to change modes on canvas */}
      <div 
        style={{ 
          display: "flex", 
          gap: 8, 
          alignItems: "center", 
          justifyContent: "center", 
          flexWrap: "wrap" 
        }}
      >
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

/*
Creates the div that contains a non-interactable and empty canvas so that users cannot interact with it when training is active

input:
- size: the size of the canvas (width and height)

output:
- div with a non-interactable empty canvas
*/
export function EmptyCanvas({
  size = 240,
  setUserPoint,
  setActivationsUser,
}: {
  size?: number;
  setUserPoint: (p: LatentPoint | null) => void;
  setActivationsUser: (tensors: tf.Tensor[]) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // A function that initializes the canvas when the component is first rendered, making it fully black (blank) and setting lines to be rounded
  useEffect(() => {
    const canvas = canvasRef.current;
    
    // Set the user point from canvas to null to remove its embedding from the pixi app
    setUserPoint(null);
    setActivationsUser([]);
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
  }, []);

  // Canvas and buttons div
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
        {/* Where we create the canvas and set internal interactions based on mouse events */}
        <canvas
          ref={canvasRef}
          style={{
            width: "100%",
            height: "100%",
            display: "block",
            touchAction: "none",
          }}
        />
      </div>

      {/* Where we create the buttons and click interactions to change modes on canvas */}
      <div 
        style={{ 
          display: "flex", 
          gap: 8, 
          alignItems: "center", 
          justifyContent: "center", 
          flexWrap: "wrap" 
        }}
      >
        <button
          style={{
            padding: "6px 10px",
            borderRadius: 10,
            border: "1px solid rgba(255,255,255,0.12)",
            background: "rgba(255,255,255,0.06)",
            color: "rgba(255,255,255,0.9)",
            cursor: "pointer",
          }}
          disabled={true}
        >
          Draw
        </button>

        <button
          style={{
            padding: "6px 10px",
            borderRadius: 10,
            border: "1px solid rgba(255,255,255,0.12)",
            background: "rgba(255,255,255,0.06)",
            color: "rgba(255,255,255,0.9)",
            cursor: "pointer",
          }}
          disabled={true}
        >
          Erase
        </button>

        <button
          style={{
            padding: "6px 10px",
            borderRadius: 10,
            border: "1px solid rgba(255,255,255,0.12)",
            background: "rgba(255,255,255,0.06)",
            color: "rgba(255,255,255,0.9)",
            cursor: "pointer",
          }}
          disabled={true}
        >
          Clear
        </button>
      </div>
    </div>
  );
}

// type created to keep track of dataset selection
export type DatasetKey = "mnist" | "fashion-mnist" | "cifar-10" | "notMNIST";

/*
Creates a button for dataset selection, so that users can decide what dataset to train the model on

input:
- training: a boolean that determines whether the sliders are locked or not
- label: the identifier of the dataset
- imageSrc: path to dataset representing image
- selected: a boolean to indicate whether the dataset is selected or not
- onClick: callback function for on-click updates

output:
- a stylized and interactive button with the dataset name and representative image 
*/
export function DatasetTile({
  training,
  label,
  imageSrc,
  selected,
  onClick,
}: {
  training: boolean;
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
        borderRadius: 14,
        overflow: "hidden",
        cursor: "pointer",
        border: selected? "2px solid #cd5ffc" : "1px solid rgba(255,255,255,0.12)",
        padding: 0,
        background: "black",
      }}
      disabled={!training}
    >
      {/* Dataset representative image */}
      <img
        src={imageSrc}
        alt={label}
        style={{
          width: "100%",
          height: "100%",
          objectFit: "cover",
          objectPosition: "center",
          filter: selected ? "brightness(0.95)" : "brightness(0.55)",
          transition: "0.2s ease",
        }}
      />

      {/* Dark overlay on image for readability and to facilitate visualizing which dataset is currently clicked*/}
      <div
        style={{
          position: "absolute",
          inset: 0,
          background: selected? "rgba(0,0,0,0.5)" : "rgba(0,0,0,0.7)",
        }}
      />

      {/* Centered dataset label */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "white",
          fontWeight: 800,
          fontSize: 18,
          letterSpacing: 0.2,
        }}
      >
        {label}
      </div>
    </button>
  );
}

/* 
The function to create a gradient of 256 values from provided anchors

input:
- anchors: values to interpolate between 
- steps: number of values to include in the palette

output:
- the interpolated color palette
*/
function generateContinuousPalette({
  anchors,
  steps = 256,
}: {
  anchors: number[][], 
  steps: number,
}) {
  const palette = [];
  for (let i = 0; i < steps; i++) {
    const t = i / (steps - 1);
    const scaledT = t * (anchors.length - 1);
    const index = Math.floor(scaledT);
    const fraction = scaledT - index;

    if (index >= anchors.length - 1) {
      palette.push(anchors[anchors.length - 1]);
      continue;
    }

    const c1 = anchors[index];
    const c2 = anchors[index + 1];
    
    // Linear interpolation between the two nearest anchor colors
    const r = Math.round(c1[0] + (c2[0] - c1[0]) * fraction);
    const g = Math.round(c1[1] + (c2[1] - c1[1]) * fraction);
    const b = Math.round(c1[2] + (c2[2] - c1[2]) * fraction);
    
    palette.push([r, g, b]);
  }
  return palette;
}

// const VIRIDIS_ANCHORS = [
//   [68, 1, 84],     
//   [59, 82, 139],   
//   [33, 145, 140],  
//   [94, 201, 98],   
//   [253, 231, 37]   
// ];
const MAGMA_ANCHORS = [
  [0, 0, 4],       
  [81, 18, 124],   
  [182, 54, 121],  
  [251, 136, 97],  
  [252, 253, 191]  
];
const CONTINUOUS_MAGMA = generateContinuousPalette({anchors: MAGMA_ANCHORS, steps: 256});

/*
Creates the activation map grid for convolutional layer interpretability

input:
- title: the identifier of the layer
- activations: the array of tensors with the activations to be visualized
- count: the number of filters within that layer
- columns: the number of columns of the grid

output:
- a div containing the activation map grid for a single convolutional layer 
*/
export function ActivationGrid({
  title,
  activations,
  count = 24,
  columns = 3,
  width = 45,
}: {
  title: string;
  activations: tf.Tensor[];
  count?: number;
  columns?: number;
  width?: number;
}) {
  // One persistent canvas element per filter slot, drawn into directly. Previously this rendered
  // via a throwaway `document.createElement("canvas")` + toDataURL() + <img src> per filter per
  // update - none of those are tf.js tensors, so none of it showed up in tf.memory(), but browsers
  // are slow to reclaim GPU-backed canvas/decoded-image memory under that kind of per-filter,
  // every-15-batches churn. Reusing the same <canvas> elements and drawing straight into them with
  // tf.browser.toPixels avoids the base64 round-trip and the repeated throwaway canvas/image churn.
  const canvasRefs = useRef<(HTMLCanvasElement | null)[]>([]);

  useEffect(() => {
    if (activations.length == 0) {
      canvasRefs.current.forEach(canvas => {
        canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
      });
      return;
    }

    const processActivations = async () => {
      // Squeezing batch dimension and unstacking channels
      const squeezedTensor = activations[0].squeeze([0]);
      const channelsArray = tf.unstack(squeezedTensor, 2);

      // Create the colormap tensor once
      const paletteTensor = tf.tensor2d(CONTINUOUS_MAGMA);

      // Mapping each tensor processing step into an array of promises
      const promises = channelsArray.map(async (activationTensor, i) => {
        const canvas = canvasRefs.current[i];

        const processedTensor = tf.tidy(() => {
          const min = activationTensor.min();
          const max = activationTensor.max();
          const range = max.sub(min).add(tf.scalar(1e-7));

          const indices = activationTensor.sub(min).div(range).mul(255).toInt();
          const rgbTensor = paletteTensor.gather(indices).cast('int32');
          return rgbTensor as tf.Tensor3D;
          // return activationTensor.sub(min).div(range).mul(255).toInt() as tf.Tensor2D;
        });

        // Drawing straight onto the persistent canvas for this filter slot
        if (canvas) {
          await tf.browser.toPixels(processedTensor, canvas);
        }

        // Cleaning up individual tensors
        processedTensor.dispose();
        activationTensor.dispose();
      });

      // Wait for all filters to finish rendering
      await Promise.all(promises);

      // Cleaning up individual tensors
      squeezedTensor.dispose();
      paletteTensor.dispose();
    };

    processActivations();
    return;
  }, [activations]);

  return (
    <div
      style={{
        background: "rgba(255,255,255,0.035)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 16,
        padding: 15,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        width: `${width}%`
      }}
    >
      <div 
        style={{ 
          color: "rgba(255,255,255,0.9)", 
          fontSize: 16, 
          fontWeight: 600 
        }}
      >
        {title}
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: `repeat(${columns}, 1fr)`,
          rowGap: 11,
          // padding: 5,
          placeItems: "center"
        }}
      >
        {/* Inline function to create grid of elements. Eevery element has a special square for it with a label indicating the filter number. */}
        {Array.from({ length: count }).map((_, i) => {
          // const active = i < count;
          return (
            <div
              key={i}
              style={{
                width: "85%",
                aspectRatio: "1 / 1",
                borderRadius: 8,
                border: "1px solid rgba(255,255,255,0.10)",
                background: "rgba(255,255,255,0.05)",
              }}
              title={`Filter ${i + 1}`}
            >
              <canvas
                ref={(el) => { canvasRefs.current[i] = el; }}
                style={{
                  width: "100%",
                  height: "100%",
                  borderRadius: 8,
                  objectFit: "cover",
                  display: "block",
                }}
              />
            </div>
          );
        })}
      </div>
    </div>
  );
}

/*
Creates the fully-connected layer grid, designed for interpretability only when the user draws an input

input:
- title: the identifier of the layer
- count: the number of neurons within that layer
- rowsPerColumn: the maximum number rows we can have on a column for the layer

output:
- a div containing the fully-connected layer activation grid used for interpretability of a single input drawn by the user
*/
export function FCGrid({
  title,
  fcActivations,
  count = 64,
  rowsPerColumn = 16,
}: {
  title: string;
  fcActivations: tf.Tensor[];
  count?: number;
  rowsPerColumn?: number;
}) {
  const cols = Math.ceil(count / rowsPerColumn);
  const [fcFilterActivations, setFcFilterActivations] = useState<number[]>([])

  useEffect(() => {
    if (fcActivations.length == 0) {
      setFcFilterActivations(Array(count).fill(1/count));
      return;
    }

    const processActivations = async () => {
      
      // Squeezing batch dimension and normalizing tensor to get the values
      const squeezedTensor = fcActivations[0].squeeze([0]);
      
      const processedTensor = tf.tidy(() => {
        const min = squeezedTensor.min();
        const max = squeezedTensor.max();
        const range = max.sub(min).add(tf.scalar(1e-7));
        return squeezedTensor.sub(min).div(range) as tf.Tensor;
      });

      setFcFilterActivations(Array.from(processedTensor.toFloat().dataSync()));

      // Cleaning up individual tensors
      processedTensor.dispose();
      squeezedTensor.dispose();

      return;
    }

    processActivations();
    return;
  }, [fcActivations]);

  const isUniform = fcFilterActivations.length > 0 && fcFilterActivations.every(v => v === fcFilterActivations[0]);

  return (
    <div
      style={{
        background: "rgba(255,255,255,0.035)",
        border: "1px solid rgba(255,255,255,0.08)",
        borderRadius: 14,
        padding: 10,
      }}
    >
      <div
        style={{
          color: "rgba(255,255,255,0.9)",
          fontSize: 16,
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
          gridTemplateColumns: `repeat(${cols}, 12px)`,
          gridAutoRows: '12px',
          columnGap: 8,
          rowGap: 3,
          padding: 6,
          justifyContent: "center"
        }}
      >
        {/* Inline function to create grid of elements. Every element has a special square for it with a label indicating the neuron number and the activation intensity of that neuron. */}
        {fcFilterActivations.map((v, i) => {
          let bg;
          if (isUniform) {
            bg = "rgba(255,255,255,0.05)";
          } else {
            const colorIndex = Math.min(255, Math.max(0, Math.floor(v * 255)));
            const [r, g, b] = CONTINUOUS_MAGMA[colorIndex] || [0, 0, 0];
            bg = `rgb(${r}, ${g}, ${b})`;
          }

          const col = Math.floor(i / rowsPerColumn);
          const row = i % rowsPerColumn;

          return (
            <div
              key={i}
              style={{
                gridColumn: col + 1,
                gridRow: row + 1,
                width: 12,
                height: 12,
                background: bg,
                borderRadius: 1,
              }}
              title={`Neuron ${i}: ${v.toFixed(3)}`}
            />
          );
        })}
      </div>
    </div>
  );
}

/*
Creates a hoverable info-button

input:
- text: the text that will be shown when the user hovers over the info-button

output:
- a div with an hoverable info-button
*/
export function InfoButton({
  text,
}: {
  text: string;
}) {
  // State tracking for hovering effect and tooltip positioning
  const [hovered, setHovered] = useState(false);
  
  const [placeLeft, setPlaceLeft] = useState(false);
  const wrapperRef = useRef<HTMLDivElement>(null);
  
  // When hovered is changed, it decides if tooltip is going to be positioned to the right or to the left based on available space
  useEffect(() => {
    if (!hovered || !wrapperRef.current) return;

    const rect = wrapperRef.current.getBoundingClientRect();
    const spaceRight = window.innerWidth - rect.right;
    const max_width = 400;
    const left = 20;

    setPlaceLeft(spaceRight < max_width + left);
  }, [hovered]);

  return (
    <div
      style={{
        position: "relative",
        display: "inline-block",
      }}
    >
      {/* Info icon */}
      <div
        style={{
          width: 18,
          height: 18,
          borderRadius: "50%",
          background: "rgba(255,255,255,0.15)",
          color: "white",
          fontSize: 14,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          cursor: "help",
          userSelect: "none",
          paddingTop: 1
        }}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
      >
        i
      </div>

      {/* Tooltip */}
      <div
        style={{
          position: "absolute",
          left: placeLeft ? "auto" : 20,
          right: placeLeft ? 20 : "auto",
          top: -10,
          width: "max-content",
          maxWidth: 400,
          background: "#1e2025",
          color: "rgba(255,255,255,0.9)",
          fontSize: 14,
          padding: "10px 12px",
          borderRadius: 8,
          border: "1px solid rgba(255,255,255,0.08)",
          boxShadow: "0 6px 20px rgba(0,0,0,0.4)",
          opacity: hovered ? 1 : 0,
          transition: "opacity 0.15s ease",
          zIndex: hovered? 1 : -1,
          userSelect: hovered ? "text" : "none",
          textAlign: "justify"
        }}
      >
        {text}
      </div>
    </div>
  );
}

// Definition of helper data types for latentSpace component
export type LatentPoint = {
  id: number;
  x: number;
  y: number;
  label: string | number;
  imageSrc: tf.Tensor;
  imageSrcUrl: string;
  color: number;
  radius: number;
};

type InternalPoint = LatentPoint & {
  sx: number;
  sy: number;
  tx: number;
  ty: number;
  ss: number;
  ts: number;
  sspa: number;
  ssta: number;
  sprite?: Sprite;
  strokeSprite?: Sprite;
};

type HoverState = {
  id: number;
  x: number;
  y: number;
  label: string | number;
  imageSrcUrl: string;
};

type LatentSpaceProps = {
  points: LatentPoint[];
  userPoint: LatentPoint | null;
  width: number;
  height: number;
  padding?: number;
  durationMs?: number;
  backgroundColor?: number;
  dataset: string;
};

/*
Interpolation helper function

input:
- a: source number
- b: targprevet number
- t: timestep representing fraction of movement from on number to the next

output:
- the intermediate position of the point
*/
function lerp({
  a,
  b,
  t
}: {
  a: number,
  b: number,
  t: number
}) {
  return a + (b - a) * t;
}

/*
The function that makes the animation of point movement smoother. Accelerates point moevement for t < 0.5, decelerates for t >= 0.5

input:
- t: timestep of interpolation

output:
- the amount of movement for a particle on a certain step
*/
function easeInOutCubic({
  t
}: {
  t: number
}) {
  return t < 0.5? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

/*
Creates the circle texture for points with a standard radius

inputs:
- app: the Pixijs application

-output: the rendered circle texture
*/
function createCircleTexture({
  app
}: {
  app: Application
}) {
  const g = new Graphics();
  const radius = 30;
  const pad = 6;

  g.circle(radius + pad, radius + pad, radius).fill(0xffffff);

  const texture = app.renderer.generateTexture({
    resolution: 2,
    antialias: true,
    target: g,
  });

  g.destroy();
  return texture;
}

/*
Creates the stroke texture that will be shown around the points

inputs:
- app: the Pixijs application

output: the rendered circle texture
*/
function createStrokeTexture({
    app
  }: {
    app: Application
  })
 {
  const g = new Graphics();
  const radius = 30;
  const strokeWidth = 6;
  
  g.circle(radius, radius, radius).fill({ color: 0x000000, alpha: 0 }).stroke({ width: strokeWidth, color: 0xffffff });
  
  const texture = app.renderer.generateTexture({ 
    resolution: 10, 
    antialias: true, 
    target: g 
  });

  g.destroy();

  return texture;
}

/*
LatentSpace component in the website

input:
  - points: an array of internal latent points to be rendered and animated in the 2D plane
  - userPoint: the point representing the user's current drawing/input in the latent space
  - width: the fixed width of the PIXI canvas rendering area
  - height: the fixed height of the PIXI canvas rendering area
  - padding: the padding (in pixels) applied to the boundaries of the scatter plot
  - durationMs: the length of interpolation/emerge animations in milliseconds
  - backgroundColor: the hex color representation for the PIXI canvas background
  - dataset: string identifying the dataset to apply appropriate hover labels

output:
  - A React node containing an interactive PIXI canvas that handles spatial interpolation, sprite rendering, and HTML-based hover tooltips for the visualization of the latent space
*/
export function LatentSpace({
  points,
  userPoint,
  width,
  height,
  padding = 50,
  durationMs = 500,
  backgroundColor = 0x0f1115,
  dataset="mnist",
}: LatentSpaceProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const appRef = useRef<Application | null>(null);
  const pointsContainerRef = useRef<Container | null>(null);
  const pointTextureRef = useRef<Texture | null>(null);
  const strokeTextureRef = useRef<Texture | null>(null);

  const previousPointsRef = useRef<Map<number, InternalPoint>>(new Map());
  const animationFrameRef = useRef<number | null>(null);
  const userAnimationFrameRef = useRef<number | null>(null);

  const [hovered, setHovered] = useState<HoverState | null>(null);

  // Normalize incoming coordinates to screen coordinates
  const normalizedPoints = useMemo(() => {
    if (points.length === 0) return [];

    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);

    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);

    const spanX = Math.max(maxX - minX, 1e-6);
    const spanY = Math.max(maxY - minY, 1e-6);

    return points.map((p) => {
      const tx = padding + ((p.x - minX) / spanX) * (width - 2 * padding);
      const ty = padding + ((p.y - minY) / spanY) * (height - 2 * padding);

      return {
        ...p,
        tx,
        ty,
        sx: tx,
        sy: ty,
      };
    });
  }, [points]);

  const normalizedUserPoint = useMemo(() => {
    if (userPoint !== null) {
      const xs = points.map((p) => p.x);
      const ys = points.map((p) => p.y);

      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);

      const spanX = Math.max(maxX - minX, 1e-6);
      const spanY = Math.max(maxY - minY, 1e-6);

      const tx = padding + ((userPoint.x - minX) / spanX) * (width - 2 * padding);
      const ty = padding + ((userPoint.y - minY) / spanY) * (height - 2 * padding);

      return {
        ...userPoint,
        tx,
        ty,
        sx: tx,
        sy: ty,
      };
    }

    return null;
  }, [userPoint]);

  // Create Pixi app once
  useEffect(() => {
    if (!hostRef.current) return;

    let mounted = true;

    // The function that sets up the pixi canvas and other pixi elements
    const setup = async () => {
      const app = new Application();

      await app.init({
        width,
        height,
        backgroundColor,
        antialias: true,
      });

      // If the component was destroyed during the await for the initialization, destroy the pixi app 
      if (!mounted) {
        app.destroy(true);
        return;
      }

      // Attach the pixi canvas to the page element 
      hostRef.current!.appendChild(app.canvas);
      appRef.current = app;

      const pointsContainer = new Container();

      app.stage.addChild(pointsContainer);
      pointsContainerRef.current = pointsContainer;

      pointTextureRef.current = createCircleTexture({app});
      strokeTextureRef.current = createStrokeTexture({app});
    };

    setup();

    // Cleanup that runs after the component unmounts
    return () => {
      mounted = false;

      // Destroy the pixi app
      if (appRef.current) {
        appRef.current.destroy(true, { children: true, texture: true });
        appRef.current = null;
      }

      pointsContainerRef.current = null;
      pointTextureRef.current = null;
    };
  }, []);

  // Render/update points with interpolation and animates them
  useEffect(() => {
    const app = appRef.current;
    const container = pointsContainerRef.current;
    const pointTexture = pointTextureRef.current;
    const strokeTexture = strokeTextureRef.current;

    if (!app || !container || !pointTexture || !strokeTexture) return;

    // Cancel old animation when new points arrive
    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }

    const prevMap = previousPointsRef.current;
    const nextMap = new Map<number, InternalPoint>();

    // Remove old sprites for points that disappeared
    const nextIds = new Set(normalizedPoints.map((p) => p.id));
    for (const [id, oldPoint] of prevMap.entries()) {
      if (!nextIds.has(id) && oldPoint.sprite && oldPoint.strokeSprite) {
        container.removeChild(oldPoint.sprite);
        container.removeChild(oldPoint.strokeSprite);
        oldPoint.sprite.destroy();
        oldPoint.strokeSprite.destroy();
      }
    }

    // Create/update point objects
    for (const p of normalizedPoints) {
      const prev = prevMap.get(p.id);

      // If point exists reuse sprite, else create a new one
      let sprite: Sprite;
      let strokeSprite: Sprite;

      // Defining aesthetic and animation variables
      const baseRadius = 30;
      const targetScale = p.radius / baseRadius;
      let sScale = 0;
      let sSpriteAlpha = 0;
      let sStrokeAlpha = 0;
      
      if (prev?.sprite && prev?.strokeSprite) {
        sprite = prev.sprite;
        strokeSprite = prev.strokeSprite
        sScale = targetScale;
        sSpriteAlpha = 0.75;
        sStrokeAlpha = 0.4;
      } else {
        sprite = new Sprite(pointTexture);
        strokeSprite = new Sprite(strokeTexture);
        
        // Setting point parameters
        sprite.anchor.set(0.5);
        strokeSprite.anchor.set(0.5);

        sprite.scale.set(0);
        strokeSprite.scale.set(0);

        sprite.tint = p.color;

        sprite.alpha = 0;
        strokeSprite.alpha = 0;

        // Converting image tensor to data URL
        const localCanvas = document.createElement('canvas');
        
        const processedTensor = tf.tidy(() => {
          return (p.imageSrc.mul(255)).toInt(); 
        }) as tf.Tensor3D;

        tf.browser.toPixels(processedTensor, localCanvas).then(() => {
          const dataUrl = localCanvas.toDataURL();
          p.imageSrcUrl = dataUrl;
          processedTensor.dispose();
        });

        // Setting point interactions
        sprite.eventMode = "static";
        sprite.on("pointerover", () => {
          setHovered({
            id: p.id,
            x: sprite.x,
            y: sprite.y,
            label: DATASET_LABELS.get(dataset)?.[p.label as number] || p.label,
            imageSrcUrl: p.imageSrcUrl,
          });
        });

        sprite.on("pointerout", () => {
          setHovered(null);
        });

        container.addChild(sprite);
        container.addChild(strokeSprite);
      }

      sprite.x = prev ? prev.sx : p.tx;
      sprite.y = prev ? prev.sy : p.ty;
      strokeSprite.x = prev ? prev.sx : p.tx;
      strokeSprite.y = prev ? prev.sy : p.ty;
      nextMap.set(p.id, {
        ...p,
        sx: prev ? prev.sx : p.tx,
        sy: prev ? prev.sy : p.ty,
        tx: p.tx,
        ty: p.ty,
        ss: sScale,
        ts: targetScale,
        sspa: sSpriteAlpha,
        ssta: sStrokeAlpha,
        sprite,
        strokeSprite
      });
    }

    // Function to animate point movement
    const start = performance.now();
    const animate = (now: number) => {
      const elapsed = now - start;

      // Getting the t paramenter for smooth interpolation movement
      const rawT = Math.min(elapsed / durationMs, 1);
      const t = easeInOutCubic({t: rawT});

      // Update point sprite positions, scales and alphas to be re-rendered during the next animation request
      for (const point of nextMap.values()) {
        // Movement animation
        point.sprite!.x = lerp({a: point.sx, b: point.tx, t: t});
        point.sprite!.y = lerp({a: point.sy, b: point.ty, t: t});
        point.strokeSprite!.x = lerp({a: point.sx, b: point.tx, t: t});
        point.strokeSprite!.y = lerp({a: point.sy, b: point.ty, t: t});
      
        // Emerge animation
        const currentScale = lerp({a: point.ss, b: point.ts, t: t});
        point.sprite!.scale.set(currentScale);
        point.strokeSprite!.scale.set(currentScale);
        point.sprite!.alpha = lerp({a: point.sspa, b: 0.75, t: t});
        point.strokeSprite!.alpha = lerp({a: point.ssta, b: 0.4, t: t});
      }

      // Disabling hovering during point animation
      if (hovered) {
        setHovered(null)
      }

      // Animation execution and post-animation variable restoration
      if (rawT < 1) {
        animationFrameRef.current = requestAnimationFrame(animate);
      } else {
        for (const point of nextMap.values()) {
          point.sx = point.tx;
          point.sy = point.ty;
          point.sprite!.x = point.tx;
          point.sprite!.y = point.ty;
          point.strokeSprite!.x = point.tx;
          point.strokeSprite!.y = point.ty;
          point.sprite!.scale.set(point.ts);
          point.strokeSprite!.scale.set(point.ts);
          point.sprite!.alpha = 0.75;
          point.strokeSprite!.alpha = 0.4;
        }

        previousPointsRef.current = nextMap;
        animationFrameRef.current = null;
      }
    };

    // Kicking off first animation
    animationFrameRef.current = requestAnimationFrame(animate);

    return () => {
      if (animationFrameRef.current !== null) {
        cancelAnimationFrame(animationFrameRef.current);
        animationFrameRef.current = null;
      }
    };
  }, [normalizedPoints]);

  // Render user input point in the latent space
  useEffect(() => {
    const app = appRef.current;
    const container = pointsContainerRef.current;
    const pointTexture = pointTextureRef.current;
    const strokeTexture = strokeTextureRef.current;

    if (!app || !container || !pointTexture || !strokeTexture) return;

    // Cancel old animation if new user point arrive
    if (userAnimationFrameRef.current !== null) {
      cancelAnimationFrame(userAnimationFrameRef.current);
      userAnimationFrameRef.current = null;
    }

    // If the point is null then remove its sprite from the embedding space
    if (normalizedUserPoint === null) {
      if (container.children.length > 2 * points.length) {
        const lastChild = container.children[container.children.length - 1];
        const prevLastChild = container.children[container.children.length - 2];
        container.removeChild(lastChild);
        container.removeChild(prevLastChild);
        lastChild.destroy();
        prevLastChild.destroy();
      }
      return;
    };

    // Removing last user point if another drawing comes
    if (container.children.length > 2 * points.length) {
      const lastChild = container.children[container.children.length-1];
      const prevLastChild = container.children[container.children.length-2];
      container.removeChild(lastChild);
      container.removeChild(prevLastChild);
      lastChild.destroy();
      prevLastChild.destroy();
    }

    // Create point object
    let sprite: Sprite;
    let strokeSprite: Sprite;
    sprite = new Sprite(pointTexture);
    strokeSprite = new Sprite(strokeTexture);

    // Setting point parameters, including animation
    sprite.anchor.set(0.5);
    strokeSprite.anchor.set(0.5);

    const baseRadius = 30;
    const targetScale = normalizedUserPoint.radius/baseRadius;

    sprite.scale.set(0);
    strokeSprite.scale.set(0);
    sprite.alpha = 0;
    strokeSprite.alpha = 0;

    sprite.tint = normalizedUserPoint.color;
    strokeSprite.tint = 0xffffff;

    // Converting image tensor to data URL
    const localCanvas = document.createElement('canvas');
    
    const processedTensor = tf.tidy(() => {
      return (userPoint!.imageSrc.mul(255)).toInt(); 
    }) as tf.Tensor3D;

    tf.browser.toPixels(processedTensor, localCanvas).then(() => {
      const dataUrl = localCanvas.toDataURL();
      normalizedUserPoint.imageSrcUrl = dataUrl;
      processedTensor.dispose();
    });

    // Setting point interactions
    sprite.eventMode = "static";
    sprite.on("pointerover", () => {
      setHovered({
        id: normalizedUserPoint.id,
        x: sprite.x,
        y: sprite.y,
        label: DATASET_LABELS.get(dataset)?.[normalizedUserPoint.label as number] || normalizedUserPoint.label,
        imageSrcUrl: normalizedUserPoint.imageSrcUrl,
      });
    });

    sprite.on("pointerout", () => {
      setHovered(null);
    });
    
    sprite.x = normalizedUserPoint.sx;
    sprite.y = normalizedUserPoint.sy;
    strokeSprite.x = normalizedUserPoint.sx;
    strokeSprite.y = normalizedUserPoint.sy;
    container.addChild(sprite);
    container.addChild(strokeSprite);

    // Animate emergence of user point
    const animStart = performance.now();
    const animateUserPoint = (now: number) => {
      const elapsed = now - animStart;
      const rawT = Math.min(elapsed / durationMs, 1);
      const t = easeInOutCubic({t: rawT});

      const currentScale = targetScale * t;
      sprite.scale.set(currentScale);
      strokeSprite.scale.set(currentScale);
      sprite.alpha = 0.9 * t;
      strokeSprite.alpha = 0.95 * t;

      if (rawT < 1) {
        userAnimationFrameRef.current = requestAnimationFrame(animateUserPoint);
      } else {
        sprite.scale.set(targetScale);
        strokeSprite.scale.set(targetScale);
        sprite.alpha = 0.9;
        strokeSprite.alpha = 0.95;
        userAnimationFrameRef.current = null;
      }
    };

    userAnimationFrameRef.current = requestAnimationFrame(animateUserPoint);

    return () => {
      if (userAnimationFrameRef.current !== null) {
        cancelAnimationFrame(userAnimationFrameRef.current);
      }
    };

  }, [normalizedUserPoint]);

  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        borderRadius: 12,
        overflow: "hidden",
        background: "#0f1115",
      }}
    >
      <div ref={hostRef} style={{ width: "100%", height: "100%" }} />

      {hovered && (
        <div
          style={{
            position: "absolute",
            left: Math.min(hovered.x + 14, width - 145),
            top: Math.min(hovered.y + 14, height - 145),
            width: 96,
            borderRadius: 10,
            background: "rgba(20,20,24,0.96)",
            border: "1px solid rgba(255,255,255,0.08)",
            color: "white",
            pointerEvents: "none",
            boxShadow: "0 10px 25px rgba(0,0,0,0.35)",
            zIndex: 5,
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            alignItems: "center"
          }}
        >
          <img
            src={hovered.imageSrcUrl}
            alt={String(hovered.label)}
            style={{
              width: 96,
              height: 96,
              objectFit: "contain",
              background: "white",
              display: "block",
              margin: "0 auto 2px auto",
            }}
          />

          <div style={{ fontSize: 13, fontWeight: 700}}>
            {userPoint && hovered.id == userPoint.id? "Prediction" : "Label"}: {hovered.label}
          </div>
        </div>
      )}
    </div>
  );
}