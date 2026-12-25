<script lang="ts">
	import { resolve } from '$app/paths';
	import CodeBlock from '#lib/components/CodeBlock.svelte';
	import { REPO } from '#lib/site.ts';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
</script>

<svelte:head>
	<title>{data.example.name} · MachLearn examples</title>
	<meta name="description" content={data.example.summary} />
</svelte:head>

<div class="wrap page">
	<p><a href={resolve('/examples')}>All examples</a></p>
	<h1>{data.example.name}</h1>
	<p>{data.example.summary}</p>
	<CodeBlock code={data.command} label="Run it" />
	<CodeBlock code={data.code} label="examples/{data.example.name}.rs" />
	<p><a href="{REPO}/blob/main/examples/{data.example.name}.rs">View on GitHub</a></p>

	{#if data.related.length}
		<h2>More in {data.example.group.toLowerCase()}</h2>
		<ul>
			{#each data.related as { name } (name)}
				<li><a href={resolve('/examples/[name]', { name })}>{name}</a></li>
			{/each}
		</ul>
	{/if}
</div>

<style>
	.page {
		display: grid;
		grid-template-columns: minmax(0, 56rem);
		gap: 1.25rem;
		padding-top: clamp(1rem, 3vw, 2.5rem);
	}

	h1 {
		font: 400 clamp(1.4rem, 1rem + 2vw, 2.25rem) / 1.2 var(--mono);
		letter-spacing: -0.03em;
		overflow-wrap: anywhere;
	}

	h2 {
		margin-top: 2rem;
		font-size: 1.25rem;
	}

	ul {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem 1.5rem;
		margin: 0;
		padding: 0;
		list-style: none;
		font-family: var(--mono);
		font-size: 0.9rem;
	}
</style>
