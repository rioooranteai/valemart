/**
 * Collapsible sidebar sections: a `.filter-section-header[data-section=X]` toggles
 * `#XSection`.
 * @param {ParentNode} root
 */
export function setupCollapsibles(root = document) {
    root.querySelectorAll('.filter-section-header').forEach((header) => {
        const content = document.getElementById(`${header.dataset.section}Section`);
        if (!content) return;
        header.setAttribute('aria-expanded', String(content.classList.contains('show')));
        header.addEventListener('click', () => {
            const open = content.classList.toggle('show');
            header.classList.toggle('active', open);
            header.setAttribute('aria-expanded', String(open));
        });
    });
}
