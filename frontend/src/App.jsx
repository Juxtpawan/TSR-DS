import React, { useEffect, useState } from 'react';

function App() {
  const [data, setData] = useState({ image: "", crop: "", label: "Scanning...", speed: "0ms", fps: "0 FPS" });
  const [history, setHistory] = useState([]);

  useEffect(() => {
    // Connect to your local FastAPI WebSocket
    const ws = new WebSocket("ws://localhost:8000/ws");

    ws.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      setData(payload);

      // If a real sign is detected, add to local history list
      const ignoredLabels = ["No Sign", "Scanning...", "Waiting...", "Uncertain..."];
      if (payload.label && !ignoredLabels.includes(payload.label) && payload.crop) {
        setHistory((prev) => {
          // Avoid duplicate consecutive entries
          if (prev.length > 0 && prev[0].label === payload.label) return prev;
          return [{ label: payload.label, crop: payload.crop, time: new Date().toLocaleTimeString() }, ...prev].slice(0, 6);
        });
      }
    };

    return () => ws.close();
  }, []);

  return (
    <div className="bg-[#0a0a0a] text-[#e0e0e0] min-h-screen p-5 font-sans">
      <header className="border-b-2 border-[#333] mb-8 pb-3 flex justify-between items-center">
        <h1 className="m-0 text-3xl font-bold text-white">
          Traffic Sign <span className="text-[#00ff88]">AI Vision</span>
        </h1>
        <div className="text-xs text-[#888] bg-[#222] px-4 py-1.5 rounded-full uppercase tracking-wider">
          Neural Inference Engine
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-[1.5fr_1fr] gap-8">
        
        {/* LEFT COLUMN: Main Live Feed */}
        <div className="flex flex-col gap-5">
          <div className="relative bg-black rounded-2xl overflow-hidden border border-[#444] shadow-2xl">
            <img 
              src={data.image ? `data:image/jpeg;base64,${data.image}` : "https://via.placeholder.com/640x480?text=Waiting+for+Camera..."} 
              className="w-full block min-h-[400px]" 
              alt="Live Feed" 
            />
            <div className="absolute top-5 right-5 bg-black/80 px-4 py-2 rounded-lg text-[#00ff88] font-bold border border-[#00ff88] text-sm tabular-nums shadow-lg flex gap-3 divide-x divide-[#00ff88]/30">
              <span>LATENCY: {data.speed}</span>
              <span className="pl-3">FPS: {data.fps}</span>
            </div>
          </div>
          
          {/* Active Detection Status */}
          <div className="bg-[#1a1a1a] p-6 rounded-2xl border border-[#333] flex items-center gap-6 shadow-inner">
            <div className="flex-1">
              <div className="text-[#888] text-[10px] uppercase tracking-[0.2em] mb-1 font-semibold">Current Identification</div>
              <div className="text-3xl text-white font-extrabold tracking-tight">
                {data.label === "Scanning..." ? (
                  <span className="text-[#444] animate-pulse">Scanning Environment...</span>
                ) : (
                  <span className="bg-gradient-to-r from-white to-[#00ff88] bg-clip-text text-transparent">
                    {data.label}
                  </span>
                )}
              </div>
            </div>
            {data.crop && (
              <div className="text-center">
                <div className="text-[#888] text-[9px] mb-1.5 font-bold uppercase tracking-widest">Region</div>
                <img 
                  src={`data:image/jpeg;base64,${data.crop}`} 
                  className="w-24 h-24 rounded-xl border-2 border-[#00ff88] object-cover shadow-[0_0_15px_rgba(0,255,136,0.3)] bg-black" 
                  alt="Sign Crop" 
                />
              </div>
            )}
          </div>
        </div>

        {/* RIGHT COLUMN: History & Meta */}
        <div className="bg-[#141414] p-8 rounded-2xl border border-[#333] flex flex-col h-fit">
          <h3 className="mt-0 mb-6 border-b border-[#333] pb-3 text-lg font-semibold text-white/90">Recognition Timeline</h3>
          <div className="flex flex-col gap-4 overflow-y-auto max-h-[500px] pr-2 scrollbar-thin scrollbar-thumb-[#333]">
            {history.length === 0 ? (
              <div className="text-[#444] text-center py-16 italic">Waiting for detection events...</div>
            ) : (
              history.map((item, i) => (
                <div key={i} className="flex items-center gap-4 bg-[#1e1e1e] p-4 rounded-xl border border-[#222] transition-all hover:border-[#444] hover:bg-[#252525] group">
                  <img 
                    src={`data:image/jpeg;base64,${item.crop}`} 
                    className="w-14 h-14 rounded-lg border border-[#444] group-hover:border-[#00ff88]/50 transition-colors" 
                    alt="History Crop" 
                  />
                  <div className="flex-1">
                    <div className="font-bold text-sm text-white/90">{item.label}</div>
                    <div className="text-[#666] text-[10px] mt-0.5 font-mono">{item.time}</div>
                  </div>
                </div>
              ))
            )}
          </div>

          <div className="mt-8 p-5 bg-[#002211]/30 rounded-xl border border-[#004422] group shadow-lg">
            <h4 className="m-0 mb-3 text-xs font-bold text-[#00ff88] uppercase tracking-[0.1em]">Pipeline Architecture</h4>
            <div className="text-[11px] text-[#888] leading-relaxed font-medium">
              <div className="flex items-center gap-2 mb-1">
                <span className="w-1.5 h-1.5 rounded-full bg-[#00ff88]/50"></span>
                <span>Stage 1: YOLOv11 Tensor Localization</span>
              </div>
              <div className="flex items-center gap-2 mb-1">
                <span className="w-1.5 h-1.5 rounded-full bg-[#00ff88]/50"></span>
                <span>Stage 2: Keras MobileNet-inspired Classifier</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-[#00ff88]/50"></span>
                <span>Data Flow: Asynchronous WebSocket Binary Stream</span>
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
}

export default App;
