
const API = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

const feed = $("feed");
const input = $("input");
const sendBtn = $("sendBtn");
const welcome = $("welcome");

let threadId = null;
let mode = "new"; // new | chat | review
let busy = false;
let conversations = [];


// =====================================
// 1. HELPERS
// =====================================

function el(tag, cls, text) {

    const node = document.createElement(tag);

    if (cls) node.className = cls;

    if (text !== undefined) {
        node.textContent = text;
    }

    return node;
}


function add(node) {

    feed.append(node);

    $("scroll").scrollTop = $("scroll").scrollHeight;

    return node;
}


// Render Markdown safely
function markdown(text) {

    const node = el("div", "answer");

    node.innerHTML = DOMPurify.sanitize(
        marked.parse(String(text ?? ""))
    );

    node.querySelectorAll("a").forEach((a) => {

        a.target = "_blank";
        a.rel = "noopener noreferrer";

    });

    return node;
}


function addAnswer(text) {

    add(markdown(text));

    const copy = add(
        el("button", "copy", "Copy")
    );

    copy.onclick = async () => {

        await navigator.clipboard.writeText(text);

        copy.textContent = "Copied";

    };
}


function showError(message) {

    add(
        el("div", "card error", message)
    );

}


function refreshControls(status) {

    sendBtn.disabled = busy || mode === "review";

    input.disabled = mode === "review";

    sendBtn.textContent =
        mode === "chat" ? "Send" : "Research";

    input.placeholder =
        mode === "review"
            ? "Finish the review above to continue"
            : mode === "chat"
                ? "Ask a follow-up about this report"
                : "Ask a research question";

    $("status").textContent =
        status ||
        (mode === "review"
            ? "Waiting for your review"
            : "Ready");

}


// =====================================
// 2. NORMAL HTTP REQUEST
// =====================================

async function request(path, body) {

    const options = body !== undefined
        ? {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(body)
        }
        : {};

    const res = await fetch(API + path, options);

    if (!res.ok) {

        const data = await res.json().catch(() => ({}));

        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : `Request failed (${res.status})`
        );

    }

    return res;

}


// =====================================
// 3. LOCAL REVIEW STORAGE
// =====================================

const store = {

    get(id) {

        try {

            return JSON.parse(
                localStorage.getItem("review:" + id)
            );

        } catch {

            return null;

        }

    },


    set(id, value) {

        try {

            localStorage.setItem(
                "review:" + id,
                JSON.stringify(value)
            );

        } catch {}

    },


    remove(id) {

        try {

            localStorage.removeItem(
                "review:" + id
            );

        } catch {}

    }

};


// =====================================
// 4. NORMAL GRAPH EXECUTION
// =====================================

async function runWorkflow(path, body) {

    busy = true;

    refreshControls("Researching...");

    const trail = add(
        el("ol", "trail")
    );

    const working = el(
        "li",
        "working",
        "Waiting for research to finish..."
    );

    trail.append(working);

    try {

        const res = await request(path, body);

        const data = await res.json();

        // Human review required
        if (data.status === "review") {

            threadId = data.thread_id;

            store.set(
                threadId,
                data.review
            );

            showReview(data.review);

        }

        // Research completed
        else if (data.status === "completed") {

            threadId = data.thread_id;

            store.remove(threadId);

            showResult(data.result);

        }

        else {

            throw new Error(
                "Unexpected response from backend."
            );

        }

        return true;

    } catch (err) {

        showError(err.message);

        return false;

    } finally {

        working.remove();

        busy = false;

        refreshControls();

        // Refresh sidebar after research
        loadHistory();

    }

}


// =====================================
// 5. HUMAN REVIEW
// =====================================

function showReview(review) {

    mode = "review";

    const card = el(
        "div",
        "card review"
    );

    card.append(
        el("h3", "", "Your review is needed")
    );

    if (typeof review === "string") {

        card.append(
            markdown(review)
        );

    }

    else if (review) {

        for (const [key, value] of Object.entries(review)) {

            const text =
                typeof value === "string"
                    ? value
                    : "```json\n" +
                      JSON.stringify(value, null, 2) +
                      "\n```";

            card.append(
                el(
                    "strong",
                    "",
                    key.replace(/_/g, " ")
                ),

                markdown(text)
            );

        }

    }

    const feedback = el("textarea");

    feedback.placeholder =
        "Feedback (required to request changes)";

    const row = el("div", "row");

    const approve = el(
        "button",
        "primary",
        "Approve"
    );

    const reject = el(
        "button",
        "",
        "Request changes"
    );

    row.append(approve, reject);

    card.append(feedback, row);

    add(card);


    async function decide(approved) {

        const note = feedback.value.trim();

        if (busy) return;

        if (!approved && !note) {
            return feedback.focus();
        }

        approve.disabled = true;
        reject.disabled = true;

        mode = "new";

        const ok = await runWorkflow(
            "/review",
            {
                thread_id: threadId,
                approved: approved,
                feedback: note || null
            }
        );

        if (!ok) {

            mode = "review";

            approve.disabled = false;
            reject.disabled = false;

            refreshControls();

        }

    }


    approve.onclick = () => decide(true);

    reject.onclick = () => decide(false);

}


// =====================================
// 6. FINAL RESEARCH RESULT
// =====================================

function showResult(result) {

    if (!result.final_report) {

        mode = "new";

        return showError(
            "The research finished without a report. Try rephrasing your question."
        );

    }

    mode = "chat";

    const meta = el("div", "meta");

    if (result.evidence_score != null) {

        meta.append(
            el(
                "span",
                "",
                `Evidence score: ${result.evidence_score}`
            )
        );

    }

    if (result.citation_valid != null) {

        meta.append(
            el(
                "span",
                "",
                result.citation_valid
                    ? "Citations verified"
                    : "Citations need checking"
            )
        );

    }

    if (meta.children.length) {
        add(meta);
    }

    // Display final report
    addAnswer(result.final_report);

    // Display citation sources
    const sources = Object.values(
        result.citation_sources || {}
    );

    if (!sources.length) return;

    const box = el("details", "card");

    box.append(
        el(
            "summary",
            "",
            `Sources (${sources.length})`
        )
    );

    const list = el("ol");

    for (const source of sources) {

        const url =
            typeof source === "string"
                ? source
                : source?.url || source?.source || "";

        const label =
            source?.title ||
            url ||
            JSON.stringify(source);

        const item = el("li");

        if (/^https?:\/\//i.test(url)) {

            const a = el("a", "", label);

            a.href = url;

            a.target = "_blank";

            a.rel = "noopener noreferrer";

            item.append(a);

        }

        else {

            item.textContent = label;

        }

        list.append(item);

    }

    box.append(list);

    add(box);

}


// =====================================
// 7. CONTINUOUS AI CONVERSATION
// =====================================

async function sendChat(message) {

    busy = true;

    refreshControls("Thinking...");

    const bubble = add(
        el("div", "user", message)
    );

    try {

        const res = await request(
            "/chat",
            {
                thread_id: threadId,
                message: message
            }
        );

        const data = await res.json();

        addAnswer(data.answer);

    }

    catch (err) {

        bubble.remove();

        input.value = message;

        showError(err.message);

    }

    finally {

        busy = false;

        refreshControls();

        loadHistory();

    }

}


// =====================================
// 8. CONVERSATION HISTORY
// =====================================

async function loadHistory() {

    try {

        const res = await request(
            "/conversations"
        );

        const data = await res.json();

        // Backend returns conversations array
        conversations = Array.isArray(data.conversations)
            ? data.conversations
            : [];

        // Normalize backend fields
        conversations = conversations.map((c) => ({

            ...c,

            // Backend may return question or title
            title: c.question || c.title || "New research",

            thread_id: c.thread_id

        }));

        renderHistory();

    }

    catch (err) {

        console.error(
            "History loading failed:",
            err
        );

        $("history").replaceChildren(
            el(
                "p",
                "",
                "Can't reach the server. Start the backend, then reload."
            )
        );

    }

}


// =====================================
// 9. RENDER HISTORY IN SIDEBAR
// =====================================

function renderHistory() {

    const query = $("filter").value
        .trim()
        .toLowerCase();

    const items = conversations.filter((c) => {

        return String(c.title)
            .toLowerCase()
            .includes(query);

    });

    $("history").replaceChildren(

        ...items.map((c) => {

            const button = el(
                "button",

                c.thread_id === threadId
                    ? "active"
                    : "",

                c.title
            );

            button.title = c.title;

            button.onclick = () => {

                openConversation(c.thread_id);

            };

            return button;

        })

    );

    if (!items.length) {

        $("history").append(
            el(
                "p",
                "",
                query
                    ? "No matching research found."
                    : "No research found."
            )
        );

    }

}


// =====================================
// 10. OPEN EXISTING CONVERSATION
// =====================================

async function openConversation(id) {

    if (busy) return;

    busy = true;

    refreshControls("Loading conversation...");

    try {

        const res = await request(
            "/conversations/" + encodeURIComponent(id)
        );

        const data = await res.json();

        threadId = id;

        feed.replaceChildren();

        // Restore previous messages
        for (const m of data.messages || []) {

            if (m.role === "human") {

                add(
                    el("div", "user", m.content)
                );

            }

            else if (m.role === "ai") {

                addAnswer(m.content);

            }

        }

        // Restore pending human review
        const pending = store.get(id);

        if (pending) {

            showReview(pending);

        }

        else if (
            (data.messages || []).some(
                (m) => m.role === "ai"
            )
        ) {

            mode = "chat";

        }

        else {

            mode = "new";

            showError(
                "This conversation does not contain an AI response yet."
            );

        }

    }

    catch (err) {

        showError(err.message);

    }

    finally {

        busy = false;

        refreshControls();

        renderHistory();

        $("sidebar").classList.remove("open");

    }

}


// =====================================
// 11. FRONTEND EVENTS
// =====================================


// Submit research or follow-up chat

$("composer").onsubmit = (e) => {

    e.preventDefault();

    const text = input.value.trim();

    if (!text || busy || mode === "review") {
        return;
    }

    input.value = "";

    input.style.height = "auto";


    // Existing conversation
    if (mode === "chat") {

        return sendChat(text);

    }


    // New research conversation
    threadId = null;

    mode = "new";

    feed.replaceChildren();

    add(
        el("div", "user", text)
    );

    runWorkflow(
        "/research",
        {
            question: text
        }
    );

};


// =====================================
// 12. ENTER TO SEND
// =====================================

input.onkeydown = (e) => {

    if (
        e.key === "Enter" &&
        !e.shiftKey &&
        !e.isComposing
    ) {

        e.preventDefault();

        $("composer").requestSubmit();

    }

};


// =====================================
// 13. AUTO RESIZE TEXTAREA
// =====================================

input.oninput = () => {

    input.style.height = "auto";

    input.style.height =
        input.scrollHeight + 2 + "px";

};


// =====================================
// 14. EXAMPLE QUESTIONS
// =====================================

$("examples").onclick = (e) => {

    if (e.target.tagName !== "BUTTON") {
        return;
    }

    input.value = e.target.textContent;

    $("composer").requestSubmit();

};


// =====================================
// 15. NEW RESEARCH BUTTON
// =====================================

$("newBtn").onclick = () => {

    if (busy) return;

    threadId = null;

    mode = "new";

    feed.replaceChildren(welcome);

    refreshControls();

    renderHistory();

    $("sidebar").classList.remove("open");

    input.focus();

};


// =====================================
// 16. SEARCH HISTORY
// =====================================

$("filter").oninput = renderHistory;


// =====================================
// 17. MOBILE SIDEBAR
// =====================================

$("menuBtn").onclick = () => {

    $("sidebar").classList.toggle("open");

};


// =====================================
// 18. INITIALIZATION
// =====================================

refreshControls();

loadHistory();
