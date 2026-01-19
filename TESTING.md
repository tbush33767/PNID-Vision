# Testing Guide

## Quick Start Testing Steps

### 1. Prerequisites Check

**Backend:**
- ✅ Python 3.8+ installed
- ✅ Virtual environment created (if using one)
- ✅ Dependencies installed: `pip install -r requirements.txt`
- ✅ `.env` file configured with `GEMINI_API_KEY` (optional for GPU monitoring only)

**Frontend:**
- ✅ Node.js 18+ installed
- ✅ Dependencies installed: `npm install` (in frontend directory)

### 2. Start Backend Server

Open a terminal and run:
```bash
cd backend
python -m uvicorn app.main:app --reload
```

Expected output:
- Server should start on `http://localhost:8000`
- You should see: `INFO:     Uvicorn running on http://127.0.0.1:8000`
- If GPU monitoring is not available (e.g., on macOS), you'll see warnings but the server will still run

### 3. Start Frontend Server

Open a **new terminal** (keep backend running) and run:
```bash
cd frontend
npm run dev
```

Expected output:
- Server should start on `http://localhost:5173`
- You should see: `Local: http://localhost:5173/`

### 4. Test the Application

1. **Open Browser**: Navigate to `http://localhost:5173`

2. **GPU Status Component** (New Design):
   - ✅ Check header shows GPU name (or "GPU Monitor" if no data)
   - ✅ Connection status should show "CONNECTED" (green) or "DISCONNECTED" (gray)
   - ✅ "IDLE" badge should appear in header
   - ✅ Four metric cards should display horizontally:
     - GPU Load (blue progress bar)
     - VRAM (Est.) (purple progress bar)
     - Temp (orange progress bar)
     - Power (watts value)
   - ✅ Historical chart should appear at bottom (after a few seconds of data)
   - ✅ All metrics should update in real-time (~750ms intervals)

3. **Document Upload Component**:
   - ✅ Upload a PDF or image file
   - ✅ Check that file uploads and processes (requires GEMINI_API_KEY)

4. **Training Control Component**:
   - ✅ Configure training parameters
   - ✅ Start/stop training functionality

### 5. What to Look For

**GPU Status Component (New Design):**
- ✅ Compact horizontal layout with 4 metrics
- ✅ Clean header with GPU name, connection status, and IDLE badge
- ✅ Color-coded progress bars (blue, purple, orange)
- ✅ Historical chart showing GPU load trends
- ✅ Real-time updates without page refresh
- ✅ Responsive design (should work on smaller screens)

**Potential Issues:**
- ⚠️ **No GPU Data**: If you're on macOS or don't have NVIDIA GPU, GPU metrics won't display (this is expected)
- ⚠️ **Connection Errors**: Check backend is running on port 8000
- ⚠️ **WebSocket Errors**: Check browser console for WebSocket connection issues
- ⚠️ **Styling Issues**: Verify `styles.css` is imported in `main.tsx`

### 6. Browser Console Checks

Open browser DevTools (F12) and check:
- ✅ No console errors
- ✅ WebSocket connection successful: `WebSocket connection opened`
- ✅ No 404 errors for assets
- ✅ Network tab shows WebSocket connection to `/ws/telemetry`

### 7. Remote GPU Testing (Optional)

If testing remote GPU monitoring:
1. Ensure remote GPU server is running (if using HTTP method)
2. Check `.env` file has correct `REMOTE_GPU_HOST`, `REMOTE_GPU_METHOD`, etc.
3. Verify connection to remote host
4. GPU data should display the same way as local monitoring

## Testing Checklist

- [ ] Backend server starts successfully
- [ ] Frontend server starts successfully
- [ ] Application loads in browser
- [ ] GPU Status component displays new design
- [ ] Header shows GPU name and connection status
- [ ] Four metric cards display correctly
- [ ] Progress bars show correct colors and values
- [ ] Historical chart appears and updates
- [ ] WebSocket connection is established
- [ ] Real-time updates work (metrics change over time)
- [ ] No console errors
- [ ] Responsive design works on different screen sizes

## Next Steps After Testing

If everything works:
1. ✅ Test document upload functionality
2. ✅ Test training functionality
3. ✅ Test with actual GPU (if available)
4. ✅ Test remote GPU monitoring (if configured)

If issues are found:
1. Check browser console for errors
2. Check backend terminal for error messages
3. Verify all dependencies are installed
4. Check `.env` file configuration
5. Verify GPU monitoring setup (local or remote)
