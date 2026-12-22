<%*
const GH_PAGES_BASE = "https://churroc.github.io/Reservoir-Research";

const naturalSort = (a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
const getLeadingPrefix = (name) => (name.match(/^\d+/) || [""])[0];
const getPlotNumber = (filename) => {
    const cleaned = filename.split("_")[0].replace(/[^0-9.]/g, "");
    return parseFloat(cleaned) || 0.0;
};

// Support running either from a note inside the experiment folder OR directly from a folder target
const rawTarget = tp.config.target_file || app.workspace.getActiveFile();
let expFolder = null;
let targetFile = null;
let renamedTo = null;

if (rawTarget && Array.isArray(rawTarget.children)) {
    expFolder = rawTarget;
} else if (rawTarget) {
    expFolder = rawTarget.parent;
    targetFile = rawTarget;
}

if (!expFolder || expFolder.isRoot()) {
    new Notice(`Error: Expected experiment folder, got "${expFolder?.path ?? "none"}" (target: "${rawTarget?.path ?? "none"}").`);
    return;
}

const notePath = `${expFolder.path}/${expFolder.name}.md`;

if (!targetFile) {
    const existing = app.vault.getAbstractFileByPath(notePath);
    if (existing && !Array.isArray(existing.children)) {
        targetFile = existing;
    } else {
        targetFile = await app.vault.create(notePath, "");
    }
} else if (targetFile.path !== notePath) {
    const collision = app.vault.getAbstractFileByPath(notePath);
    if (!collision) {
        await app.fileManager.renameFile(targetFile, notePath);
        targetFile = app.vault.getAbstractFileByPath(notePath) || targetFile;
        renamedTo = `${expFolder.name}.md`;
    } else if (collision !== targetFile) {
        new Notice(`Warning: Could not rename to ${expFolder.name}.md (file already exists).`);
    }
}

let text = await app.vault.read(targetFile);
const wasEmpty = text.trim().length === 0;
if (wasEmpty) {
    text = "\nblah";
}

let addedSections = 0;
let addedPlots = 0;

// 1. Gather current .ipynb, .py, and numbered subdirectories (excluding 'plots')
const children = expFolder.children || [];
const fileNames = [];

for (const child of children) {
    if (Array.isArray(child.children)) {
        if (child.name !== "plots" && /^\d/.test(child.name)) fileNames.push(child.name);
    } else if (child.extension === "ipynb" || child.extension === "py") {
        fileNames.push(child.name);
    }
}

const sections = fileNames.sort(naturalSort);

// 2. Append any newly created sections at the bottom
for (const sec of sections) {
    const header = `\n\n## \`${sec}\``;
    if (!text.includes(`## \`${sec}\``)) {
        text += `${header}\n- blah \n- **Plots:**\n`;
        addedSections++;
    }
}

// 3. Scan 'plots/<prefix>' subfolders (with flat 'plots/' fallback) and insert missing plots in numeric order
const plotsFolder = children.find(c => Array.isArray(c.children) && c.name === "plots");
const plotExtensions = new Set(["png", "svg", "pdf", "jpeg"]);
const vaultBasePath = app.vault.adapter.basePath || "";

if (plotsFolder && plotsFolder.children) {
    for (const sec of sections) {
        const prefix = getLeadingPrefix(sec);
        if (!prefix) continue;

        const secHeader = `## \`${sec}\``;
        const secPos = text.indexOf(secHeader);
        if (secPos === -1) continue;

        // Prefer plots/<prefix>/ subfolder; fall back to flat files in plots/ with matching prefix
        const prefixFolder = plotsFolder.children.find(
            c => Array.isArray(c.children) && c.name === prefix
        );

        const folderFiles = prefixFolder
            ? prefixFolder.children.filter(f => !Array.isArray(f.children))
            : plotsFolder.children.filter(f => !Array.isArray(f.children) && getLeadingPrefix(f.name) === prefix);

        // Track all .html files in this scope by basename
        const htmlMap = new Map();
        for (const f of folderFiles) {
            if ((f.extension || "").toLowerCase() === "html") {
                htmlMap.set(f.basename, f);
            }
        }

        const entries = folderFiles
            .filter(f => plotExtensions.has((f.extension || "").toLowerCase()))
            .map(f => {
                const relPath = prefixFolder ? `./plots/${prefix}/${f.name}` : `./plots/${f.name}`;
                const matchingHtml = htmlMap.get(f.basename) || null;
                const cleanHtmlPath = matchingHtml ? matchingHtml.path.replace(/^\/+/, "") : null;
                const htmlFileUri = matchingHtml && vaultBasePath
                    ? `file://${encodeURI(`${vaultBasePath}/${cleanHtmlPath}`)}`
                    : null;
                const ghPagesUrl = matchingHtml
                    ? `${GH_PAGES_BASE}/${encodeURI(cleanHtmlPath)}`
                    : null;

                return {
                    name: f.name,
                    basename: f.basename,
                    relPath,
                    htmlFileUri,
                    ghPagesUrl
                };
            });

        if (entries.length === 0) continue;

        const matchingPlots = entries.sort(
            (a, b) => getPlotNumber(a.name) - getPlotNumber(b.name) || naturalSort(a.name, b.name)
        );

        for (const plot of matchingPlots) {
            if (text.includes(plot.relPath) || text.includes(`![[${plot.name}`)) {
                continue;
            }

            const newPlotNum = getPlotNumber(plot.name);
            const plotBlock = (plot.htmlFileUri && plot.ghPagesUrl)
                ? `    - **${plot.basename}** ![${plot.name} #gh-only](${plot.relPath})[Click Here to Interactive Plot](${plot.ghPagesUrl}) <iframe src="${plot.htmlFileUri}" class="html-plot"></iframe>\n        - blah\n`
                : `    - **${plot.name}** ![${plot.name}](${plot.relPath})\n        - blah\n`;

            // Scope search strictly to this section
            const nextSecPos = text.indexOf("\n## `", secPos + secHeader.length);
            const sectionEnd = nextSecPos === -1 ? text.length : nextSecPos;
            const sectionSlice = text.slice(secPos, sectionEnd);

            const lines = sectionSlice.match(/[^\n]*\n|[^\n]+/g) || [];
            let inserted = false;
            let offset = secPos;

            for (const line of lines) {
                const stripped = line.trimStart();
                if (stripped.startsWith("- **") && stripped.indexOf("**", 4) !== -1) {
                    const endBold = stripped.indexOf("**", 4);
                    const plotTitle = stripped.slice(4, endBold);
                    const existingNum = getPlotNumber(plotTitle);

                    if (newPlotNum < existingNum) {
                        text = text.slice(0, offset) + plotBlock + text.slice(offset);
                        inserted = true;
                        break;
                    }
                }
                offset += line.length;
            }

            // Fallback: append under - **Plots:** if it has the highest plot number or no plots yet
            if (!inserted) {
                const plotsTag = "- **Plots:**";
                const plotsTagPos = text.indexOf(plotsTag, secPos);
                if (plotsTagPos !== -1) {
                    const lineEnd = text.indexOf("\n", plotsTagPos);
                    const insertPos = lineEnd === -1 ? text.length : lineEnd + 1;
                    const nextSectionPos = text.indexOf("\n\n## `", insertPos);
                    if (nextSectionPos === -1) {
                        if (!text.endsWith("\n")) text += "\n";
                        text += plotBlock;
                    } else {
                        text = text.slice(0, nextSectionPos) + plotBlock + text.slice(nextSectionPos);
                    }
                }
            }
            addedPlots++;
        }
    }
}

// 4. Save changes and report status
const changed = wasEmpty || addedSections > 0 || addedPlots > 0;
if (!changed && !renamedTo) {
    new Notice("Already up to date—no new sections or plots found.");
} else {
    if (changed) {
        await app.vault.process(targetFile, () => text);
    }
    const renameMsg = renamedTo ? ` (renamed to ${renamedTo})` : "";
    new Notice(`Synced: +${addedSections} section(s), +${addedPlots} plot(s)${renameMsg}.`);
}
%>