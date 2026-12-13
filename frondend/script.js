
// ==========================================
// 1. CONFIGURATION
// ==========================================

const API_URL = "http://127.0.0.1:8000";


// ==========================================
// 2. SELECT HTML ELEMENTS (DOM)
// ==========================================

const questionInput = document.getElementById("researchQuestion");

const startResearchBtn = document.getElementById("startResearchBtn");

const newResearchBtn = document.getElementById("newResearchBtn");

const researchStatus = document.getElementById("researchStatus");

const statusText = document.getElementById("statusText");

const statusMessage = document.getElementById("statusMessage");

const progressBar = document.getElementById("progressBar");

const humanReview = document.getElementById("humanReview");

const reviewReport = document.getElementById("reviewReport");

const feedbackInput = document.getElementById("feedback");

const approveBtn = document.getElementById("approveBtn");

const rejectBtn = document.getElementById("rejectBtn");

const finalReport = document.getElementById("finalReport");

const reportContent = document.getElementById("reportContent");

const downloadReportBtn = document.getElementById("downloadReportBtn");


// ==========================================
// 3. APPLICATION STATE
// ==========================================

// Current LangGraph thread ID.

let currentThreadId = null;

// Current research result.

let currentReport = null;

// Current progress percentage.

let currentProgress = 5;


// ==========================================
// 4. HELPER FUNCTIONS
// ==========================================


// Show an element.

function showElement(element) {

    element.classList.remove("hidden");

}


// Hide an element.

function hideElement(element) {

    element.classList.add("hidden");

}


// Display data safely as plain text.

function displayData(element, data) {

    if (typeof data === "string") {

        element.textContent = data;

    } else {

        element.textContent = JSON.stringify(
            data,
            null,
            2
        );

    }

}


// Update research status and progress bar.

function updateStatus(message, status, progress) {

    showElement(researchStatus);

    statusText.textContent = status;

    statusMessage.textContent = message;

    const safeProgress = Math.max(
        0,
        Math.min(100, progress)
    );

    progressBar.style.width = `${safeProgress}%`;

}


// Convert node names into readable labels.

function formatNodeName(nodeName) {

    return nodeName
        .replace(/_/g, " ")
        .replace(/\b\w/g, char => char.toUpperCase());

}


// Disable or enable buttons.

function setLoading(button, loading, originalText) {

    button.disabled = loading;

    button.textContent = loading
        ? "Please wait..."
        : originalText;

}


// Reset the complete interface.

function resetInterface() {

    currentThreadId = null;

    currentReport = null;

    currentProgress = 5;

    questionInput.value = "";

    feedbackInput.value = "";

    hideElement(researchStatus);

    hideElement(humanReview);

    hideElement(finalReport);

    progressBar.style.width = "0%";

    startResearchBtn.disabled = false;

    startResearchBtn.textContent = "Start Research →";

    approveBtn.disabled = false;

    rejectBtn.disabled = false;

    questionInput.focus();

}


// ==========================================
// 5. STREAMING RESPONSE READER
// ==========================================

async function consumeStream(response) {

    // Check HTTP response.

    if (!response.ok) {

        throw new Error(
            `Backend error: ${response.status}`
        );

    }

    if (!response.body) {

        throw new Error(
            "Streaming response body is unavailable."
        );

    }


    // Create stream reader.

    const reader = response.body.getReader();

    const decoder = new TextDecoder();

    let buffer = "";

    let terminalEventReceived = false;


    // --------------------------------------
    // PROCESS ONE SERVER-SENT EVENT
    // --------------------------------------

    async function processEvent(eventBlock) {

        const lines = eventBlock.split(/\r?\n/);

        const dataLines = lines
            .filter(line => line.startsWith("data:"))
            .map(line => line.slice(5).trimStart());

        // Ignore empty events.

        if (dataLines.length === 0) {

            return;

        }


        // Convert SSE data into JavaScript object.

        const jsonData = dataLines.join("\n");

        let event;

        try {

            event = JSON.parse(jsonData);

        } catch (error) {

            console.error("Invalid streaming event:", jsonData);

            throw new Error(
                "Received invalid data from the backend."
            );

        }


        // ----------------------------------
        // EVENT 1: AGENT PROGRESS
        // ----------------------------------

        if (event.type === "progress") {

            currentProgress = Math.min(
                currentProgress + 12,
                85
            );

            const nodeLabel = formatNodeName(
                event.node || "Research Agent"
            );

            updateStatus(
                event.message || `${nodeLabel} completed.`,
                nodeLabel,
                currentProgress
            );

            console.log(
                "LangGraph node completed:",
                event.node,
                event
            );

        }


        // ----------------------------------
        // EVENT 2: HUMAN REVIEW
        // ----------------------------------

        else if (event.type === "review") {

            terminalEventReceived = true;

            currentThreadId = event.thread_id;

            updateStatus(
                "Research is waiting for your approval.",
                "Review Required",
                90
            );

            displayReview(event.review);

            console.log(
                "Human review required:",
                event.review
            );

        }


        // ----------------------------------
        // EVENT 3: RESEARCH COMPLETED
        // ----------------------------------

        else if (event.type === "completed") {

            terminalEventReceived = true;

            currentThreadId = event.thread_id;

            updateStatus(
                "Research completed successfully!",
                "Completed",
                100
            );

            displayFinalReport(event.result);

            console.log(
                "Research completed:",
                event.result
            );

        }


        // ----------------------------------
        // EVENT 4: BACKEND ERROR
        // ----------------------------------

        else if (event.type === "error") {

            terminalEventReceived = true;

            throw new Error(
                event.message || "Unknown backend error."
            );

        }

        else {

            console.warn(
                "Unknown streaming event:",
                event
            );

        }

    }


    // --------------------------------------
    // READ STREAM CHUNKS
    // --------------------------------------

    try {

        while (true) {

            const { value, done } = await reader.read();

            if (done) {

                break;

            }


            // Decode incoming bytes into text.

            buffer += decoder.decode(
                value,
                { stream: true }
            );


            // SSE events are separated by blank lines.

            const events = buffer.split(/\r?\n\r?\n/);

            // Keep incomplete event for next chunk.

            buffer = events.pop();


            // Process complete events.

            for (const eventBlock of events) {

                await processEvent(eventBlock);

            }

        }


        // Flush remaining decoder bytes.

        buffer += decoder.decode();


        // Process the final buffered event.

        if (buffer.trim()) {

            await processEvent(buffer);

        }


        // Detect unexpected stream termination.

        if (!terminalEventReceived) {

            throw new Error(
                "The stream ended before research completed or requested human review."
            );

        }

    }

    finally {

        reader.releaseLock();

    }

}


// ==========================================
// 6. START RESEARCH
// ==========================================

async function startResearch() {

    const question = questionInput.value.trim();


    // Validate question.

    if (!question) {

        alert("Please enter a research question.");

        questionInput.focus();

        return;

    }


    try {

        // Reset previous research data.

        currentThreadId = null;

        currentReport = null;

        currentProgress = 5;


        // Disable button.

        setLoading(
            startResearchBtn,
            true,
            "Start Research →"
        );


        hideElement(humanReview);

        hideElement(finalReport);


        // Initial status.

        updateStatus(
            "Sending your question to the research agents...",
            "Initializing",
            5
        );


        // Send POST request to streaming endpoint.

        const response = await fetch(
            `${API_URL}/research/stream`,
            {

                method: "POST",

                headers: {

                    "Content-Type": "application/json",

                    "Accept": "text/event-stream"

                },

                body: JSON.stringify({

                    question: question

                })

            }
        );


        // Read streaming response.

        await consumeStream(response);

    }

    catch (error) {

        console.error(
            "Research Error:",
            error
        );

        updateStatus(
            error.message,
            "Research Failed",
            currentProgress
        );

        alert(
            "Unable to start research: " + error.message
        );

    }

    finally {

        setLoading(
            startResearchBtn,
            false,
            "Start Research →"
        );

    }

}


// ==========================================
// 7. DISPLAY HUMAN REVIEW
// ==========================================

function displayReview(reviewData) {

    // Hide final report.

    hideElement(finalReport);


    // Show human review section.

    showElement(humanReview);


    // Display review information safely.

    displayData(
        reviewReport,
        reviewData
    );


    // Clear previous feedback.

    feedbackInput.value = "";


    // Scroll to review section.

    humanReview.scrollIntoView({

        behavior: "smooth",

        block: "start"

    });

}


// ==========================================
// 8. SUBMIT HUMAN REVIEW
// ==========================================

async function submitReview(approved) {

    // Check active thread.

    if (!currentThreadId) {

        alert("No active research thread found.");

        return;

    }


    const feedback = feedbackInput.value.trim();

    const button = approved
        ? approveBtn
        : rejectBtn;

    const originalText = approved
        ? "Approve Research"
        : "Request Revision";


    try {

        // Prevent duplicate review submissions.

        approveBtn.disabled = true;

        rejectBtn.disabled = true;


        updateStatus(

            approved
                ? "Resuming research after approval..."
                : "Sending feedback to research agents...",

            "Resuming Workflow",

            90

        );


        currentProgress = 90;


        // Send review decision to FastAPI.

        const response = await fetch(
            `${API_URL}/review/stream`,
            {

                method: "POST",

                headers: {

                    "Content-Type": "application/json",

                    "Accept": "text/event-stream"

                },

                body: JSON.stringify({

                    thread_id: currentThreadId,

                    approved: approved,

                    feedback: feedback

                })

            }
        );


        // Read streaming response.

        await consumeStream(response);

    }

    catch (error) {

        console.error(
            "Review Error:",
            error
        );

        updateStatus(
            error.message,
            "Review Failed",
            currentProgress
        );

        alert(
            "Unable to submit review: " + error.message
        );

    }

    finally {

        approveBtn.disabled = false;

        rejectBtn.disabled = false;

        approveBtn.textContent = "Approve Research";

        rejectBtn.textContent = "Request Revision";

    }

}


// ==========================================
// 9. DISPLAY FINAL REPORT
// ==========================================

function displayFinalReport(result) {

    // Store final research result.

    currentReport = result;


    // Hide human review.

    hideElement(humanReview);


    // Show final report.

    showElement(finalReport);


    // Extract Markdown report.

    const markdown = result?.final_report;


    if (typeof markdown === "string" && markdown.length > 0) {

        // Check whether Markdown libraries are loaded.

        if (
            typeof marked !== "undefined" &&
            typeof DOMPurify !== "undefined"
        ) {

            // Convert Markdown into HTML.

            const html = marked.parse(markdown);


            // Sanitize HTML before displaying.

            reportContent.innerHTML = DOMPurify.sanitize(html);

        }

        else {

            // Safe fallback if libraries are unavailable.

            reportContent.textContent = markdown;

            console.warn(
                "Marked.js or DOMPurify is not loaded."
            );

        }

    }

    else {

        // Fallback to structured report if Markdown is missing.

        const structuredReport = result?.structured_report;

        if (structuredReport) {

            displayData(
                reportContent,
                structuredReport
            );

        }

        else {

            displayData(
                reportContent,
                result
            );

        }

    }


    // Update status.

    updateStatus(
        "Your research report is ready.",
        "Completed",
        100
    );


    // Scroll to report.

    finalReport.scrollIntoView({

        behavior: "smooth",

        block: "start"

    });

}


// ==========================================
// 10. DOWNLOAD RESEARCH REPORT
// ==========================================

function downloadReport() {

    if (!currentReport) {

        alert("No research report available.");

        return;

    }


    // Convert report into JSON.

    const reportJSON = JSON.stringify(

        currentReport,

        null,

        2

    );


    // Create downloadable Blob.

    const blob = new Blob(

        [reportJSON],

        {

            type: "application/json"

        }

    );


    // Generate temporary URL.

    const url = URL.createObjectURL(blob);


    // Create download link.

    const link = document.createElement("a");

    link.href = url;

    link.download = "research_report.json";


    // Trigger download.

    document.body.appendChild(link);

    link.click();

    link.remove();


    // Clean up URL.

    setTimeout(() => {

        URL.revokeObjectURL(url);

    }, 1000);

}


// ==========================================
// 11. EVENT LISTENERS
// ==========================================


// Start research.

startResearchBtn.addEventListener(
    "click",
    startResearch
);


// Approve research.

approveBtn.addEventListener(

    "click",

    () => submitReview(true)

);


// Reject research / request revision.

rejectBtn.addEventListener(

    "click",

    () => submitReview(false)

);


// Download report.

downloadReportBtn.addEventListener(

    "click",

    downloadReport

);


// Start new research.

newResearchBtn.addEventListener(

    "click",

    resetInterface

);
