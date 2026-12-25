<script lang="ts">
	import data from '#lib/data/iris-runs.json';

	const species = [
		{ name: 'setosa', color: 'var(--series-1)', label: { x: 2.15, y: 0.25 }, anchor: 'start' },
		{ name: 'versicolor', color: 'var(--series-2)', label: { x: 5.05, y: 1.02 }, anchor: 'start' },
		{ name: 'virginica', color: 'var(--series-3)', label: { x: 4.95, y: 2.3 }, anchor: 'end' }
	];
	const colorOf = Object.fromEntries(species.map(({ name, color }) => [name, color]));

	// Shape repeats what colour says, so species never depend on colour alone.
	const shapes: Record<string, string> = {
		setosa: 'M-5 0a5 5 0 1 0 10 0a5 5 0 1 0-10 0z',
		versicolor: 'M0-6L5.8 4.6H-5.8z',
		virginica: 'M-4.6-4.6H4.6V4.6H-4.6z'
	};

	const width = 600;
	const height = 400;
	const margin = { top: 12, right: 12, bottom: 44, left: 44 };
	const x = (value: number) =>
		margin.left + ((value - 0.7) / (7.1 - 0.7)) * (width - margin.left - margin.right);
	const y = (value: number) =>
		height - margin.bottom - (value / 2.7) * (height - margin.top - margin.bottom);

	let seed = $state(0);
	let hovered = $state<number | null>(null);
	let svg: SVGSVGElement;

	const run = $derived(data.runs[seed]);
	const predictions = $derived(new Map(run.heldOut.map((row, i) => [row, run.predicted[i]])));
	const training = $derived(data.flowers.map((_, row) => row).filter((row) => !predictions.has(row)));
	const missed = $derived(
		run.heldOut.filter((row) => predictions.get(row) !== data.flowers[row].species)
	);
	// Misses are drawn last so nothing covers them.
	const heldOut = $derived([...run.heldOut.filter((row) => !missed.includes(row)), ...missed]);

	function nearest(event: PointerEvent) {
		const box = svg.getBoundingClientRect();
		const px = ((event.clientX - box.left) / box.width) * width;
		const py = ((event.clientY - box.top) / box.height) * height;
		let best = 24;
		let found: number | null = null;
		// Many flowers share coordinates; later (topmost) marks win ties.
		for (const row of [...training, ...heldOut]) {
			const distance = Math.hypot(x(data.flowers[row].x) - px, y(data.flowers[row].y) - py);
			if (distance <= best) [best, found] = [distance, row];
		}
		hovered = found;
	}
</script>

{#snippet mark(row: number)}
	{const flower = $derived(data.flowers[row])}
	<path
		d={shapes[flower.species]}
		transform="translate({x(flower.x)} {y(flower.y)})"
		fill={colorOf[flower.species]}
	/>
{/snippet}

<figure>
	<fieldset>
		<legend>Random seed</legend>
		<div class="seeds">
			{#each data.runs as option (option.seed)}
				<label>
					<input
						type="radio"
						name="seed"
						value={option.seed}
						bind:group={seed}
						onchange={() => (hovered = null)}
					/>
					<span>{option.seed}</span>
				</label>
			{/each}
		</div>
	</fieldset>

	<p class="result" aria-live="polite">
		<strong>{(run.accuracy * 100).toFixed(1)}%</strong>
		<span>
			{run.heldOut.length - missed.length} of {run.heldOut.length} held-out flowers classified correctly
		</span>
	</p>

	<div class="plot">
		<svg
			bind:this={svg}
			viewBox="0 0 {width} {height}"
			role="img"
			aria-label="Petal length against petal width for 150 iris flowers. With seed {seed}, {missed.length} of {run
				.heldOut.length} held-out flowers are misclassified."
			onpointermove={nearest}
			onpointerdown={nearest}
			onpointerleave={() => (hovered = null)}
		>
			{#each [0, 0.5, 1, 1.5, 2, 2.5] as tick (tick)}
				<line class="grid" x1={margin.left} x2={width - margin.right} y1={y(tick)} y2={y(tick)} />
				<text x={margin.left - 10} y={y(tick)} dy="0.35em" text-anchor="end">{tick}</text>
			{/each}
			{#each [1, 2, 3, 4, 5, 6, 7] as tick (tick)}
				<text x={x(tick)} y={height - margin.bottom + 18} text-anchor="middle">{tick}</text>
			{/each}
			<text x={width - margin.right} y={height - 6} text-anchor="end">Petal length, cm</text>
			<text x={margin.left + 6} y={margin.top + 6}>Petal width, cm</text>

			<g class="training">
				{#each training as row (row)}{@render mark(row)}{/each}
			</g>
			<g class="held-out">
				{#each heldOut as row (row)}{@render mark(row)}{/each}
			</g>
			{#each missed as row (row)}
				<circle class="miss" cx={x(data.flowers[row].x)} cy={y(data.flowers[row].y)} r="11" />
			{/each}
			{#each species as { name, label, anchor } (name)}
				<text class="name" x={x(label.x)} y={y(label.y)} text-anchor={anchor}>{name}</text>
			{/each}
			{#if hovered !== null}
				<circle
					class="hover"
					cx={x(data.flowers[hovered].x)}
					cy={y(data.flowers[hovered].y)}
					r="9"
				/>
			{/if}
		</svg>

		{#if hovered !== null}
			{const flower = $derived(data.flowers[hovered])}
			{const predicted = $derived(predictions.get(hovered))}
			<div
				class={['tip', { flip: flower.x > 4 }]}
				style:left="{(x(flower.x) / width) * 100}%"
				style:top="{(y(flower.y) / height) * 100}%"
			>
				<strong>{flower.x} × {flower.y} cm</strong>
				<span>Species: {flower.species}</span>
				<span>{predicted ? `Predicted: ${predicted}` : 'Used for training'}</span>
			</div>
		{/if}
	</div>

	<ul class="legend">
		{#each species as { name, color } (name)}
			<li>
				<svg viewBox="-8 -8 16 16" aria-hidden="true"><path d={shapes[name]} fill={color} /></svg>
				{name}
			</li>
		{/each}
		<li>
			<svg viewBox="-8 -8 16 16" aria-hidden="true">
				<path d={shapes.setosa} fill="var(--ink-2)" opacity="0.3" />
			</svg>
			faded: training
		</li>
		<li>
			<svg viewBox="-8 -8 16 16" aria-hidden="true"><circle class="miss" r="6.5" /></svg>
			circled: misclassified
		</li>
	</ul>

	<details>
		<summary>Held-out flowers as a table</summary>
		<div class="table">
			<table>
				<thead>
					<tr><th>Length, cm</th><th>Width, cm</th><th>Species</th><th>Predicted</th></tr>
				</thead>
				<tbody>
					{#each heldOut.toReversed() as row (row)}
						{const flower = $derived(data.flowers[row])}
						<tr>
							<td>{flower.x}</td>
							<td>{flower.y}</td>
							<td>{flower.species}</td>
							<td>
								{predictions.get(row)}{predictions.get(row) === flower.species ? '' : ' (wrong)'}
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</details>
</figure>

<style>
	figure {
		margin: 0;
		min-width: 0;
	}

	fieldset {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.25rem 0.9rem;
		margin: 0;
		padding: 0;
		border: 0;
	}

	legend {
		float: left;
		padding: 0;
		font-weight: 600;
	}

	.seeds {
		display: flex;
		flex-wrap: wrap;
	}

	.seeds label {
		position: relative;
		cursor: pointer;
	}

	.seeds input {
		position: absolute;
		inset: 0;
		margin: 0;
		opacity: 0;
		cursor: inherit;
	}

	.seeds span {
		display: grid;
		place-items: center;
		width: 2rem;
		height: 2.25rem;
		border-radius: 4px;
		font-variant-numeric: tabular-nums;
	}

	.seeds label:hover span {
		background: var(--sunken);
	}

	.seeds input:checked + span {
		background: var(--ink);
		color: var(--surface);
	}

	.seeds input:focus-visible + span {
		outline: 2px solid var(--series-1);
		outline-offset: 2px;
	}

	.result {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0 0.75rem;
		margin: 0.5rem 0 0.75rem;
		color: var(--ink-2);
	}

	.result strong {
		min-width: 5.6rem;
		color: var(--ink);
		font-size: 2rem;
		font-weight: 650;
		line-height: 1.2;
		letter-spacing: -0.03em;
	}

	.plot {
		position: relative;
	}

	.plot svg {
		display: block;
		width: 100%;
		height: auto;
		overflow: visible;
	}

	text {
		fill: var(--ink-2);
		font: 400 13px var(--sans);
		font-variant-numeric: tabular-nums;
	}

	text.name {
		fill: var(--ink);
		font-size: 15px;
		font-weight: 600;
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 4px;
	}

	/* The drawing shrinks with the screen, so its text grows to stay readable. */
	@media (max-width: 40rem) {
		text {
			font-size: 20px;
		}

		text.name {
			font-size: 23px;
		}
	}

	.grid {
		stroke: var(--line);
	}

	.training {
		opacity: 0.28;
	}

	.held-out path {
		stroke: var(--surface);
		stroke-width: 2px;
		paint-order: stroke;
	}

	.miss,
	.hover {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}

	.hover {
		stroke-width: 1.5;
	}

	.tip {
		position: absolute;
		z-index: 1;
		display: grid;
		padding: 0.5rem 0.75rem;
		border-radius: 4px;
		background: var(--ink);
		color: var(--surface);
		font-size: 0.875rem;
		line-height: 1.4;
		white-space: nowrap;
		pointer-events: none;
		transform: translate(16px, -50%);
	}

	.tip.flip {
		transform: translate(calc(-100% - 16px), -50%);
	}

	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1.1rem;
		margin: 0.5rem 0 0;
		padding: 0;
		list-style: none;
		font-size: 0.9rem;
		color: var(--ink-2);
	}

	.legend li {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}

	.legend svg {
		width: 1rem;
		height: 1rem;
	}

	details {
		margin-top: 0.75rem;
		font-size: 0.9rem;
	}

	summary {
		cursor: pointer;
	}

	.table {
		max-height: 18rem;
		overflow: auto;
		margin-top: 0.5rem;
	}

	td {
		font-variant-numeric: tabular-nums;
	}
</style>
