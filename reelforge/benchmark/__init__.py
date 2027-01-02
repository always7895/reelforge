from __future__ import annotations

import argparse
import importlib as _importlib
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reelforge.media import tool

__all__ = ['AxisResult', 'EXCELLENCE_PASS_SCORE', 'ExcellenceReport', 'STYLE_BENCHMARKS', 'STYLE_BENCHMARK_ALIASES', 'StyleBenchmark', 'StyleThresholds', 'ViralReference',
  'benchmark_summary', 'evaluate_visual_excellence', 'get_style_benchmark', 'list_all_references', 'list_style_benchmarks']
@dataclass(frozen=True)
class ViralReference:
    ref_id: str
    title: str
    creator_or_brand: str
    style_id: str
    source_url: str
    public_scale_note: str
    hook_0_2s: str
    pacing_transitions: str
    minimal_copy_craft: str
    trust_anti_toy_signal: str
    ending_loop_mechanism: str
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
@dataclass(frozen=True)
class StyleThresholds:
    first_motion_s: float
    asl_range_s: tuple[float, float]
    min_distinct_transitions: int
    max_repeat_shot_ratio: float
    min_dynamic_range_luma: float
    min_micro_contrast: float
    min_text_free_ratio: float
    min_wcag_contrast: float
    min_excellence_score: float = 85.0
    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), 'asl_range_s': list(self.asl_range_s)}
@dataclass(frozen=True)
class StyleBenchmark:
    style_id: str
    name: str
    track_summary: str
    thresholds: StyleThresholds
    camera_profile: dict[str, Any]
    lighting_profile: dict[str, Any]
    color_profile: dict[str, Any]
    audio_profile: dict[str, Any]
    cloud_tier_priority: tuple[str, ...]
    references: tuple[ViralReference, ...]
    def to_dict(self) -> dict[str, Any]:
        return {'style_id': self.style_id, 'name': self.name, 'track_summary': self.track_summary, 'thresholds': self.thresholds.to_dict(), 'camera_profile': dict(
          self.camera_profile), 'lighting_profile': dict(self.lighting_profile), 'color_profile': dict(self.color_profile), 'audio_profile': dict(self.audio_profile),
          'cloud_tier_priority': list(self.cloud_tier_priority), 'reference_count': len(self.references), 'references': [r.to_dict() for r in self.references]}
_TRACKS = [('luxury_editorial', 'Luxury Editorial Cinema', 'Silent or whisper-paced quiet-luxury campaigns built on generous negative space, tac' 'tile macro s', (0.25, (1.8, 3.6)
  , 3, 0.35, 135.0, 15.0, 0.55, 7.0, 85.0), {'lens_mm': '50-85mm prime / 100mm macro', 'movement': 'slow orbital dolly, deliberate push-in, calm handheld breathing',
  'depth_of_field': 'shallow f/1.8-f/2.8 natural optical falloff', 'framing': 'clean headroom, generous negative space, zero crowded HUD corners'}, {'key_to_fill_ratio':
  '4:1 to 6:1 sculpted contrast', 'color_temp_k': '3800K-5200K warm directional daylight or dark-studio key', 'volumetric_haze': 'subtle directional sunbeam or studio rim bloom',
  'rim_light': 'crisp specular rim separating silhouette from dark ground', 'rolloff': 'filmic AgX highlight rolloff with rich unclipped blacks'}, {'palette_strategy':
  'muted neutral ground with one disciplined brand accent', 'contrast_curve': 'filmic S-curve, deep charcoal shadow floor', 'saturation_band':
  'controlled mid-low editorial saturation (zero neon clipping)', 'lut_hint': 'commercial_clean / warm_editorial'}, {'lufs_target': -14.4, 'true_peak_max_dbtp': -2.0,
  'sub_bass_hook_s': 0.05, 'foley_focus': 'restrained real-material micro-foley (-24 to -20 dBFS)', 'voiceover_policy': 'silent editorial preferred (zero synthetic TTS)'}, (
  'flow_2k_veo', 'colab_blender_cycles_gpu', 'comfy_flux_wan'), (('lux_apple_shot_on_iphone', 'Shot on iPhone Macro & Cinema Films', 'Apple', 'luxury_editorial',
  'https://www.apple.com', 'Flagship YouTube channel (>160M subscribers) with multi-million-view mac', 'Optical water/light macro paired with deep sub-bass pulse on fra',
  'Beat-locked alternation between slow-motion macro and wide archi', 'Near-zero mid-film copy; single restrained wordmark on clean bre',
  'Real optical refraction, authentic lens flare, disciplined dynam', 'Crisp brand title resolve with lingering acoustic tail and zero '), ('lux_rhode_quiet_luxury',
  'Rhode Lip Case & Quiet-Luxury Mirror Campaigns', 'Rhode', 'luxury_editorial', 'https://www.rhodeskin.com',
  'Hundreds of millions of cross-platform organic views on Lip Case launch ', 'Muted stone/cream palette with natural unhurried hand gesture in',
  '2.0-3.2s unhurried editorial cuts letting viewers inspect textur', 'Readable in under 1 second muted; minimal fine typography with w',
  'Natural daylight shadows, cohesive neutral palette, zero discoun', 'Aspirational walk-off or mirror glance leaving lifestyle desire '), ('lux_jacquemus_editorial',
  'Jacquemus Minimalist Fashion Vignettes', 'Jacquemus', 'luxury_editorial', 'https://www.jacquemus.com', 'Multi-million-view organic Reels and TikTok fashion films.',
  'Architectural silhouette contrast against crisp natural sun and ', 'Clean hard cuts and spatial scale jumps instead of gimmicky effe',
  'Zero voiceover; iconic sculptural silhouette carries brand memor', 'Real textile grain, calibrated outdoor sunlight, art-gallery com',
  'Abrupt confident resolve at peak visual intrigue encouraging imm'), ('lux_fenty_texture_swatch', 'Fenty Beauty Macro Texture & Swatch Films', 'Fenty Beauty',
  'luxury_editorial', 'https://fentybeauty.com', 'Major launch cycles exceeding 260M global short-form views with verified',
  'High-definition fluid drip and glossy pigment spread filling fra', '1.4-2.4s cuts alternating macro formula flow with genuine reacti',
  'Texture-first proof communicates quality without technical wall-', 'Raw realistic specular gloss and authentic skin/surface micro-de',
  'Confident close-up smile resolving cleanly to high-contrast pack'))), ('hyper_asmr_bev_food', 'Hyper-Sensory Beverage & Food ASMR',
  'Zero-language-barrier tactile food and beverage shorts driven by macro liquid physic' 's, ice clink', (0.2, (1.1, 2.6), 3, 0.35, 140.0, 18.0, 0.55, 6.0, 85.0), {'lens_mm':
  '85-100mm macro + 35mm POV tabletop', 'movement': 'speed-ramped impact push, crisp locked POV ice drop, match-cut whip', 'depth_of_field':
  'razor macro focus plane isolating droplets and crystal ice edges', 'framing': 'hero glass centered in upper-mid safe zone with sunlit tabletop depth'}, {'key_to_fill_ratio':
  '5:1 strong backlight/sidelight through translucent liquid', 'color_temp_k': '4500K-5600K crisp afternoon sunlight or studio specular', 'volumetric_haze':
  'light caustic scatter through ice and glass walls', 'rim_light': 'bright specular liquid edge and condensation bead glint', 'rolloff':
  'punchy highlights without blowing out glass speculars'}, {'palette_strategy': 'deep rich liquid contrast against bright ice highlights and warm wood', 'contrast_curve':
  'crisp high micro-contrast curve for liquid clarity', 'saturation_band': 'vibrant appetizing natural tones (never muddy grey)', 'lut_hint': 'warm_film / commercial_clean'}, {
  'lufs_target': -14.0, 'true_peak_max_dbtp': -1.5, 'sub_bass_hook_s': 0.05, 'foley_focus': 'authentic crisp ice/liquid transients (-22 to -18 dBFS, zero plastic proxies)',
  'voiceover_policy': 'zero narration; real physical foley + rhythmic bed'}, ('flow_2k_veo', 'colab_blender_cycles_gpu', 'comfy_wan_v2a'), (('asmr_bayashi_tv',
  'Bayashi TV High-Velocity Culinary Shorts', 'Bayashi TV', 'hyper_asmr_bev_food', 'https://www.youtube.com/@BayashiTV_',
  'Individual YouTube Shorts surpassing 1B views; dozens over 100M-200M vie', 'Frame-1 macro crunch or fluid impact with crisp real audio and z',
  '0.8-1.8s fast action cuts interleaved with dramatic slow-motion ', 'Zero narration and near-zero text; physical cause-and-effect spe',
  'Real culinary texture micro-detail and authentic acoustic transi', 'Instant first-bite reaction looping seamlessly back to opening m'), ('asmr_zach_choi',
  'Zach Choi Studio-Dark Food ASMR', 'Zach Choi', 'hyper_asmr_bev_food', 'https://www.youtube.com/@ZachChoi',
  'Over 15B cumulative YouTube views built on dialogue-free ASMR cinematogr', 'Ultra-close glossy macro shot against dark studio backdrop with ',
  'Silence-to-transient acoustic alternation rather than flashy tra', '100% silent narration; high-craft audio carries immersion.',
  'Clean dark-field lighting highlighting authentic specular moistu', 'Clean final bite cut with zero rambling outro.'), ('asmr_korean_home_cafe',
  'Korean Home Cafe Sunlit Pour Ecosystem', 'Korean Home Cafe Creators', 'hyper_asmr_bev_food', 'https://www.youtube.com/results?search_query=%ED%99%88%EC%B9%B4%ED%8E%98+ASMR',
  'Evergreen multi-million-view Shorts/YouTube genre (2M-8M+ per viral pour', 'Crystal ice cubes dropping into sunlit empty glass with sharp cl',
  'Ordered tactile sequence: glass -> ice -> pour cloud swirl -> li', 'Zero voiceover; clean wooden desk and sunlit shadow geometry sel',
  'Natural angled window light and true translucent refractive glas', 'Cup lift into sunlight loops smoothly back to empty glass drop.'), ('asmr_poppi_soda',
  'Poppi Color-Pop Prebiotic Soda Stories', 'Poppi', 'hyper_asmr_bev_food', 'https://drinkpoppi.com', 'Founder origin clip >26M views; official TikTok >183M cumulative views.',
  'High-contrast can pop and fizz sound stopping thumbs in under 0.', '1.5-2.2s match cuts contrasting bland routine against vibrant po',
  'Bold 5-8 word lifestyle punchlines without ingredient walls.', 'Organic natural light and genuine creator enjoyment before paid ',
  'Delighted first-sip expression cleanly framing iconic can silhou'), ('asmr_olipop_creators', 'OLIPOP Visual-Hammer Creator Flywheel', 'OLIPOP', 'hyper_asmr_bev_food',
  'https://drinkolipop.com', 'Over 1.6B hashtag views and 1.3B+ creator views with low-CPM organic lif', 'Fridge grab and frosty pour into ice within first second.',
  '1.5-2.5s ritual beats rotating angle and framing on every cut.', 'Repeatable packaging visual hammer replaces repetitive spoken sl',
  'Authentic kitchen/desk daylight and unscripted peer reactions.', 'Satisfied eyebrow-raise nod closing on clean cup/can frame.'), ('asmr_liquid_death',
  'Liquid Death High-Contrast Can Cinematography', 'Liquid Death', 'hyper_asmr_bev_food', 'https://liquiddeath.com',
  'Over 14M social followers and $1.4B brand valuation built on bold visual', 'Heavy condensation droplets and dramatic low-end impact reframin',
  'High-contrast theatrical cuts alternating macro condensation wit', 'Poster-grade minimalist headlines; zero clinical nutrition lectu',
  'Cinema-grade art direction and unmistakable metallic surface mic', 'Dramatic rim-lit hero can hold with memorable graphic silhouette'))), ('product_cinema_fooh',
  '3D Product Cinema & FOOH CGI', 'Photorealistic Cycles/VFX product choreography, physically grounded Fake Out-Of-Home' ' (FOOH) scal', (0.25, (1.6, 3.5), 3, 0.32, 140.0, 18.0,
  0.6, 6.5, 85.0), {'lens_mm': '35mm street handheld (FOOH) or 65-100mm studio orbital macro', 'movement':
  'subtle handheld parallax (FOOH) or precision orbital push + match-zoom', 'depth_of_field': 'physically matched focal blur with crisp hero pack edges', 'framing':
  'real-world architectural perspective or dark-studio floating hero pedestal'}, {'key_to_fill_ratio': '5:1 studio softbox + sharp rim, or HDRI daylight matched to street plate',
  'color_temp_k': '5000K-5600K clean commercial daylight or dramatic amber/cobalt rim', 'volumetric_haze': 'subtle atmospheric depth / backlit dust shafts', 'rim_light':
  'specular edge separation along every chamfered box/metal edge', 'rolloff': 'physically based Cycles path-tracing with AgX view transform'}, {'palette_strategy':
  'true calibrated packaging brand hues against controlled neutral/dark stage', 'contrast_curve': 'high-clarity commercial S-curve with deep shadow contact', 'saturation_band':
  'color-accurate hero pack with restrained environment saturation', 'lut_hint': 'commercial_clean'}, {'lufs_target': -14.0, 'true_peak_max_dbtp': -1.5, 'sub_bass_hook_s': 0.05,
  'foley_focus': 'grounded street ambience (FOOH) or precision mechanical/whoosh transients', 'voiceover_policy': 'minimal or silent; visual realism drives debate and rewatches'},
  ('colab_blender_cycles_gpu', 'flow_2k_veo', 'comfy_controlnet_depth'), (('fooh_maybelline_tube', 'Maybelline London Underground FOOH CGI', 'Maybelline New York / Origiful',
  'product_cinema_fooh', 'https://www.maybelline.com', 'Over 12M views within hours of launch and tens of millions across global',
  'Commuter train pulling into recognizable station wearing surreal', 'Single continuous physical tracking shot following motion arc to',
  'Zero voiceover or captions needed; visual metaphor delivers prod', 'Physically accurate metallic reflections, motion blur, and match',
  'Train departure cleanly resets empty track perspective for seaml'), ('fooh_jacquemus_paris', 'Jacquemus Rolling Le Bambino Paris FOOH', 'Jacquemus', 'product_cinema_fooh',
  'https://www.jacquemus.com', 'Multi-million-view cross-platform breakthrough establishing modern FOOH ', 'Surreal giant leather bag driving like a bus down real Parisian ',
  "Grounded pedestrian-POV camera track creating 'is this real?' do", 'Zero ad copy; viewers flood comments debating CGI realism.',
  'Matched ground contact shadows, realistic leather sheen, and nat', 'Cuts right as curiosity peaks, driving immediate replay to inspe'), ('fooh_dyson_airwrap',
  'Dyson Airwrap Coanda Airflow Demos', 'Dyson', 'product_cinema_fooh', 'https://www.dyson.com', '#dysonairwrap surpassed 2.9B-4.7B TikTok views supporting $500-$600 pric',
  'Visible aerodynamic Coanda wrap-around physics demonstrated in f', 'Hook physics -> close-up engineering detail -> authentic user su',
  "'Show, Don't Tell' physical proof replaces dense specification s", 'Precision industrial reflections and authentic unedited physical',
  'Finished reveal framing crisp industrial silhouette without push'), ('fooh_zack_d_films', 'Zack D. Films High-Contrast 3D Macro Cutaways', 'Zack D. Films',
  'product_cinema_fooh', 'https://www.youtube.com/@zackdfilms', 'Billions of Shorts views and top Tubefilter global Shorts chart rankings',
  'High-contrast 3D cutaway anomaly immediately visible at 0.2s.', 'Continuous match-zoom depth progression with zero stagnant fille',
  'Visual mechanics remain intelligible even on mute.', 'Clean PBR materials, sharp specular highlights, and tight micro-',
  "Strict 'Don't Sell Past the Close' hard resolve looping directly"))), ('anime_cinematic_cm', 'Cinematic Anime Commercial (Shinkai / MAPPA Tier)',
  'Feature-film anime commercial craft featuring stepped cel-shading, golden-hour Tynda' 'll light sha', (0.25, (1.2, 2.8), 3, 0.35, 145.0, 17.0, 0.55, 6.0, 85.0), {'lens_mm':
  '24mm dramatic sky wide + 85mm intimate sunlit macro', 'movement': 'sweeping backlit pan, wind-blown parallax, rapid sakuga cut-in', 'depth_of_field':
  'painterly background bokeh with crisp inked foreground cel edges', 'framing': 'sky-dominant rule-of-thirds with luminous lens flare diagonal'}, {'key_to_fill_ratio':
  'high-contrast golden rim backlight with cool cerulean shadow fill', 'color_temp_k': '3400K sunset gold highlights vs 7500K deep sky shadow bounce', 'volumetric_haze':
  'pronounced Tyndall sun shafts, drifting sunlit dust motes, bloom halation', 'rim_light': 'luminous white-gold cel rim line tracing glass, hair, and condensation', 'rolloff':
  'luminous anime bloom around specular star highlights'}, {'palette_strategy': 'hyper-luminous cobalt sky + warm amber sunset + jewel-tone liquid highlights', 'contrast_curve':
  'crisp 3-step cel shadow ramp with lifted luminous atmospheric haze', 'saturation_band': 'rich cinematic anime vibrancy (never flat washed pastel grey)', 'lut_hint':
  'cel_vivid'}, {'lufs_target': -14.0, 'true_peak_max_dbtp': -1.5, 'sub_bass_hook_s': 0.08, 'foley_focus': 'crisp wind chime, glass glint, ice drop, and piano/orchestral swell',
  'voiceover_policy': 'optional sparse poetic whisper or silent emotional music arc'}, ('colab_blender_cycles_gpu', 'comfy_flux_anime_wan', 'flow_2k_veo'), ((
  'anime_shinkai_beverage_cm', 'CoMix Wave / Makoto Shinkai Beverage Commercial Craft', 'CoMix Wave Films Style (Suntory / Z-Kai CM Tradition)', 'anime_cinematic_cm',
  'https://www.cwfilms.jp', 'Multi-million-view benchmark Japanese animated commercial shorts celebra', 'Sunburst cloudscape or shimmering water-droplet glass refraction',
  'Rapid 1.2-2.2s emotional montage synced to piano transients and ', 'Single poetic vertical/editorial line over expansive painted sky',
  'Multi-layered painted lighting, crisp cel-shadow color shifts, a', 'Luminous sunset product hold fading cleanly on musical resolve.'), ('anime_pocari_sweat_cm',
  'Pocari Sweat High-Energy Anime & Youth CM Series', 'Otsuka Pocari Sweat Campaigns', 'anime_cinematic_cm', 'https://pocarisweat.jp',
  'Flagship seasonal Japanese commercial campaigns routinely drawing millio', 'Kinetic forward sprint or splash motion burst breaking static in',
  'Whip-pan match cuts linking school corridor, sky, and refreshing', 'Crisp minimal tagline aligned cleanly with sky negative space.',
  'Fluid multi-frame key animation, sweeping camera perspective, ra', 'High-contrast splash freeze resolving into clean brand signature'), ('anime_kyoani_backlit_craft',
  'Kyoto Animation Backlit Everyday Light Craft', 'Kyoto Animation Visual Language', 'anime_cinematic_cm', 'https://www.kyotoanimation.co.jp',
  'Globally studied benchmark for sunlit glass refraction, dust motes, and ', 'Afternoon window light scattering through ice glass with delicat',
  'Measured emotional holds punctuated by crisp tactile close-up in', 'Visual micro-acting replaces expository dialogue.',
  'Layered chromatic aberration, soft halation bloom, rich ambient ', 'Warm calm expression resting in golden light.'), ('anime_mappa_dynamic_cm',
  'MAPPA High-Velocity Commercial Action Cinematography', 'MAPPA Visual Language', 'anime_cinematic_cm', 'https://www.mappa.co.jp',
  'Top-tier anime studio commercial shorts drawing millions of social views', 'Aggressive dynamic camera push with stark shadow silhouettes and',
  'Impact-frame cuts, whip-zooms, and speed-ramped kinetic peaks.', 'Bold kinetic title hits synced to percussion rather than explana',
  'Dramatic foreshortening, multi-plane parallax, razor-sharp contr', 'Snap impact resolve holding crisp silhouette for replay loop.'))), ('hd2d_pixel_diorama',
  'HD-2D Volumetric Pixel Diorama', 'Octopath / Sea of Stars grade hybrid 3D miniature stages combining authentic tilt-sh' 'ift shallow ', (0.25, (1.8, 3.8), 3, 0.35, 135.0, 20.0,
  0.55, 6.0, 85.0), {'lens_mm': '50-85mm tilt-shift miniature diorama lens', 'movement': 'smooth lateral diorama truck, gentle crane reveal, subtle parallax orbit',
  'depth_of_field': 'pronounced tilt-shift foreground/background bokeh with tack-sharp mid-plane', 'framing': 'isometric/3-quarter miniature stage with layered depth planes'}, {
  'key_to_fill_ratio': '6:1 warm sunset/lantern key against deep indigo ambient shadows', 'color_temp_k': '3200K warm lantern/sunset beam vs 6800K shadowed ambient',
  'volumetric_haze': 'distinct 3D volumetric light shafts cutting across miniature props', 'rim_light': 'blooming warm specular rim separating crisp pixel edges from dark shadow',
  'rolloff': '3D physical light falloff preserved before final crisp pixel quantization'}, {'palette_strategy':
  'curated 16/32-bit jewel palette enriched by real 3D warm-cool lighting bounce', 'contrast_curve': 'deep atmospheric contrast preventing muddy low-bit flatness',
  'saturation_band': 'rich warm-amber highlights and cool slate shadows', 'lut_hint': 'warm_film'}, {'lufs_target': -14.2, 'true_peak_max_dbtp': -1.8, 'sub_bass_hook_s': 0.08,
  'foley_focus': 'tactile wood/glass micro-foley blended with warm orchestral/chiptune texture', 'voiceover_policy':
  'optional minimal story title; visual diorama atmosphere leads'}, ('colab_blender_cycles_gpu', 'comfy_depth_pixel_lora', 'mini3d_hi_bit_cpu'), (('hd2d_octopath_traveler',
  'Octopath Traveler HD-2D Tilt-Shift Diorama', 'Square Enix / Acquire HD-2D', 'hd2d_pixel_diorama', 'https://www.square-enix-games.com',
  'Multi-million-selling benchmark defining the modern HD-2D miniature aest', 'Immediate miniature world depth with dramatic tilt-shift bokeh a',
  'Smooth diorama glides paired with crisp lighting-time transition', 'Refined serif chapter titles floating cleanly above diorama foca',
  'Real 3D physically cast shadows, bloom speculars, and atmospheri', 'Slow camera drift over glowing miniature scene looping seamlessl'), ('hd2d_sea_of_stars',
  'Sea of Stars Dynamic Lighting Pixel Art', 'Sabotage Studio', 'hd2d_pixel_diorama', 'https://seaofstarsgame.co',
  'Award-winning indie showcase with millions of viral trailer and clip vie', 'Real-time dynamic shadow sweep and glistening water pixel reflec',
  'Fluid day-to-dusk lighting shifts and crisp parallax camera pans', 'Pure visual storytelling through lighting mood and micro-animati',
  'Dynamic per-pixel normal lighting, specular water caustics, and ', 'Campfire/sunset ambient glow holding crisp pixel silhouettes.'), ('hd2d_triangle_strategy',
  'Triangle Strategy Volumetric Diorama Stages', 'Square Enix / Artdink', 'hd2d_pixel_diorama', 'https://www.square-enix-games.com',
  'Critically praised HD-2D showcase clips circulating widely across gaming', 'Elevated isometric diorama reveal with volumetric mist and lante',
  'Rotational stage reveals showcasing true 3D height and shadow pa', 'Minimal crisp emblem overlays respecting architectural negative ',
  'Multi-elevation 3D architecture with authentic ambient occlusion', 'Clean orbital settle framing full illuminated miniature tableau.'), ('hd2d_live_a_live',
  'Live A Live HD-2D Light-Shaft Showcase', 'Square Enix / historia', 'hd2d_pixel_diorama', 'https://www.square-enix-games.com',
  'Widely shared HD-2D transformation clips contrasting flat retro vs volum', 'Stark contrast between deep shadowed interior and blazing volume',
  'Distinct era-palette hard cuts preventing monochrome visual mono', 'Title cards kept brief and high-contrast against dark vignette e',
  'Physical particle embers, dynamic glow bounce, and calibrated ti', 'Crisp fade-through-light returning to opening silhouette.'))), ('kinetic_explainer',
  'High-Retention Kinetic Visual Explainer', 'Pin-and-Zoom spatial storytelling, editorial data graphics, and crisp visual proof c' 'utaways buil', (0.25, (1.5, 3.2), 3, 0.35,
  130.0, 16.0, 0.45, 6.5, 85.0), {'lens_mm': '35mm editorial medium + spatial macro zoom-in', 'movement': 'Pin-and-Zoom spatial dives, crisp match-cuts, structured grid slides',
  'depth_of_field': 'clean separation between subject/diagram and textured backdrop', 'framing': 'magazine-editorial grid with dedicated visual proof zone'}, {'key_to_fill_ratio':
  '3:1 crisp editorial clarity with directional separation', 'color_temp_k': '5200K neutral daylight clarity', 'volumetric_haze':
  'minimal; clarity and graphic contrast take priority', 'rim_light': 'clean edge light separating presenter or 3D diagram from dark/paper ground', 'rolloff':
  'crisp high-readability commercial contrast'}, {'palette_strategy': 'authoritative editorial ground with 1-2 functional highlight accents', 'contrast_curve':
  'clean high-contrast readability curve', 'saturation_band': 'disciplined graphic accents avoiding garish rainbow clutter', 'lut_hint': 'commercial_clean'}, {'lufs_target': -
  14.0, 'true_peak_max_dbtp': -1.5, 'sub_bass_hook_s': 0.1, 'foley_focus': 'subtle paper, UI click, and spatial whoosh accents synced within 2 frames', 'voiceover_policy':
  'crisp paced narration or tight kinetic visual callouts'}, ('colab_blender_cycles_gpu', 'flow_2k_veo', 'manim_threejs_cpu'), (('exp_cleo_abram',
  'Cleo Abram Huge If True Pin-and-Zoom Shorts', 'Cleo Abram', 'kinetic_explainer', 'https://www.youtube.com/@CleoAbram', 'Multi-million-view tech explainer Shorts benchmark.',
  'Counter-intuitive visual premise immediately paired with spatial', 'Signature Pin-and-Zoom moving from macro object into microscopic',
  'Short high-contrast anchor labels synced to visual reveal rather', 'Magazine-grade lighting, clean motion graphics easing, and real ',
  'Crisp punchline takeaway closing right on resolution without fil'), ('exp_kurzgesagt', 'Kurzgesagt High-Craft Vector Motion Shorts', 'Kurzgesagt', 'kinetic_explainer',
  'https://www.youtube.com/@kurzgesagt', 'Over 23M subscribers and billions of views on high-density visual scienc',
  'Scale-contrast visual metaphor appearing instantly in rich layer', 'Continuous morphing transitions and rhythmic scale shifts every ',
  'Diagrams carry conceptual load; text stays minimal and strictly ', 'Rich shading gradients, meticulous color harmony, and purposeful',
  'Clean visual callback closing conceptual arc cleanly.'), ('exp_vox_editorial', 'Vox Editorial Data & Visual Journalism', 'Vox', 'kinetic_explainer',
  'https://www.youtube.com/@Vox', 'Over 12M subscribers setting the global standard for editorial explainer', 'Tangible visual anomaly highlighted on archival/real footage wit',
  'Paper-texture overlays, crisp highlight reveals, and structured ', 'Newspaper-grade typographic hierarchy with generous margin breat',
  'Tactile grain, disciplined yellow/charcoal editorial palette, ve', 'Concise thesis resolve without generic subscribe begging.'), ('exp_veritasium',
  'Veritasium Cognitive-Dissonance Openers', 'Veritasium', 'kinetic_explainer', 'https://www.youtube.com/@veritasium',
  'Billions of cumulative views built on curiosity-gap physics demonstratio', 'Physical apparatus behaving against viewer intuition in the open',
  'Alternates real-world experiment cutaways with clean 3D explanat', 'Single razor-sharp question frames the entire visual test.',
  'Real physical demonstration footage paired with high-contrast vi', 'Verifies intuition right at close, leaving a strong share impuls'))), ('silent_hook_twist',
  'Silent Visual Hook & Narrative Twist', 'Dialogue-free micro-drama and physical visual comedy engineered for 0.5s conflict ho' 'oks, express', (0.2, (1.2, 2.8), 3, 0.35, 130.0,
  15.0, 0.6, 6.0, 85.0), {'lens_mm': '28-35mm wide physical action + 85mm deadpan reaction close-up', 'movement':
  'locked frame for physical comedy contrast or snap whip-pan to reveal', 'depth_of_field': 'deep-to-medium clarity so props and facial micro-expressions read instantly',
  'framing': 'clear silhouette staging with zero visual clutter behind actor'}, {'key_to_fill_ratio': '3:1 to 4:1 clean natural daylight or crisp office contrast', 'color_temp_k':
  '4800K-5600K believable everyday daylight', 'volumetric_haze': 'minimal; crisp readability of facial micro-expressions first', 'rim_light':
  'clean separation keeping subject silhouette crisp against room background', 'rolloff': 'natural cinematic skin-tone rolloff'}, {'palette_strategy':
  'grounded relatable everyday environment with hero prop pop', 'contrast_curve': 'clean filmic contrast keeping faces luminous and crisp', 'saturation_band':
  'naturalistic cinema tones', 'lut_hint': 'warm_film'}, {'lufs_target': -14.0, 'true_peak_max_dbtp': -1.5, 'sub_bass_hook_s': 0.05, 'foley_focus':
  'punchy physical contact SFX synced within 2 frames of action peaks', 'voiceover_policy': 'zero spoken dialogue; body language and visual irony carry 100%'}, ('flow_2k_veo',
  'colab_blender_cycles_gpu', 'comfy_wan_i2v'), (('twist_daniel_labelle', 'Daniel LaBelle Physical Comedy Shorts', 'Daniel LaBelle', 'silent_hook_twist',
  'https://www.youtube.com/@DanielLaBelle', 'Multiple dialogue-free YouTube Shorts exceeding 1B-1.5B views.', 'Immediate physical burst of absurd everyday motion within 0.5 se',
  'Beat-sharp action hard cuts escalating kinetic contrast every 1.', 'Zero dialogue and zero explanatory text; universally readable si',
  'Real physical staging, crisp lighting, and razor-timed movement ', 'Unexpected physical payoff cutting hard on peak punchline for re'), ('twist_khaby_lame',
  'Khaby Lame Silent Friction-to-Simple Reversal', 'Khaby Lame', 'silent_hook_twist', 'https://en.wikipedia.org/wiki/Khaby_Lame',
  'Most-followed TikTok creator globally with multi-billion silent short vi', 'Immediately displays frustrating overcomplicated routine in firs',
  'Clean friction-to-solution hard cut without wasted transition fl', 'Zero words; deadpan expression and simple gesture seal the point',
  'Unpretentious authentic framing and honest visual contrast.', 'Iconic calm hand-gesture visual hammer staying memorable after s'), ('twist_duolingo_scrub_daddy',
  'Duolingo x Scrub Daddy Brand Reversal Shorts', 'Duolingo & Scrub Daddy', 'silent_hook_twist', 'https://ads.tiktok.com',
  'Single crossover short >13M views; regional series >34M impressions with', 'Familiar workplace/everyday expectation disrupted by an unexpect',
  '3-act tension buildup reserving brand hero payoff for the comedi', 'Sparse situational captions; comedic acting drives comments and ',
  'Self-aware anti-ad pacing that respects viewer entertainment fir', 'Hard cut at twist peak triggering comment-section debate and rep'), ('twist_zach_king',
  'Zach King Match-Cut Visual Illusion Shorts', 'Zach King', 'silent_hook_twist', 'https://www.youtube.com/@ZachKing',
  'Billions of cross-platform views including record-setting TikTok viral i', 'Ordinary physical action framed cleanly to set up visual expecta',
  'Frame-exact match cuts turning everyday props into impossible tr', 'Zero text explanation; visual surprise forces immediate rewind.',
  'Matched camera lighting, shadows, and clean continuity across ev', 'Visual reveal loops seamlessly back to starting frame for >100% ')))]
STYLE_BENCHMARKS: dict[str, StyleBenchmark] = {r[0]: StyleBenchmark(r[0], r[1], r[2], StyleThresholds(*r[3]), r[4], r[5], r[6], r[7], r[8], tuple(ViralReference(*x) for x in r[9]
  )) for r in _TRACKS}
STYLE_BENCHMARK_ALIASES: dict[str, str] = {'luxury': 'luxury_editorial', 'editorial': 'luxury_editorial', 'quiet_luxury': 'luxury_editorial', 'asmr': 'hyper_asmr_bev_food',
  'beverage': 'hyper_asmr_bev_food', 'food_asmr': 'hyper_asmr_bev_food', 'fooh': 'product_cinema_fooh', 'product_3d': 'product_cinema_fooh', 'product_cinema':
  'product_cinema_fooh', 'anime': 'anime_cinematic_cm', 'shinkai': 'anime_cinematic_cm', 'mappa': 'anime_cinematic_cm', 'hd2d': 'hd2d_pixel_diorama', 'pixel_diorama':
  'hd2d_pixel_diorama', 'octopath': 'hd2d_pixel_diorama', 'explainer': 'kinetic_explainer', 'pin_and_zoom': 'kinetic_explainer', 'silent_twist': 'silent_hook_twist',
  'micro_drama': 'silent_hook_twist'}
def get_style_benchmark(style_id: str) -> StyleBenchmark:
    key = STYLE_BENCHMARK_ALIASES.get(style_id.strip().lower().replace('-', '_').replace(' ', '_'), style_id.strip().lower().replace('-', '_').replace(' ', '_'))
    if key not in STYLE_BENCHMARKS:
        raise ValueError(f'unknown benchmark style {style_id!r}; expected one of: {sorted(STYLE_BENCHMARKS)}')
    return STYLE_BENCHMARKS[key]
def list_style_benchmarks() -> list[StyleBenchmark]:
    return list(STYLE_BENCHMARKS.values())
def list_all_references() -> list[ViralReference]:
    return [r for b in STYLE_BENCHMARKS.values() for r in b.references]
def benchmark_summary(style_id: str) -> dict[str, Any]:
    return {**get_style_benchmark(style_id).to_dict(), 'forecast': {'status': 'UNVERIFIED', 'note': 'Craft parity only; reach UNVERIFIED.'}}
EXCELLENCE_PASS_SCORE, _IMAGE_EXTS = (85.0, {'.png', '.jpg', '.jpeg', '.webp', '.bmp'})
_AXIS_WEIGHTS: dict[str, float] = {'dynamic_range_rolloff': 0.22, 'micro_contrast_sharpness': 0.18, 'shot_diversity_anti_repeat': 0.2, 'pacing_transition_variety': 0.16,
  'typography_breathing_space': 0.12, 'opening_impact_av_sync': 0.12}
@dataclass(frozen=True)
class AxisResult:
    axis: str
    weight: float
    score: float
    passed: bool
    metrics: dict[str, Any]
    defects: tuple[str, ...]
    def to_dict(self) -> dict[str, Any]:
        return {'axis': self.axis, 'weight': self.weight, 'score': round(self.score, 2), 'passed': self.passed, 'metrics': dict(self.metrics), 'defects': list(self.defects)}
@dataclass(frozen=True)
class ExcellenceReport:
    style_id: str
    source: str
    input_kind: str
    overall_score: float
    pass_threshold: float
    verdict: str
    axes: tuple[AxisResult, ...]
    hard_defects: tuple[str, ...]
    fixes: tuple[dict[str, str], ...]
    benchmark_refs: tuple[str, ...]
    forecast: dict[str, str]
    def to_dict(self) -> dict[str, Any]:
        return {'style_id': self.style_id, 'source': self.source, 'input_kind': self.input_kind, 'overall_score': round(self.overall_score, 2), 'pass_threshold':
          self.pass_threshold, 'verdict': self.verdict, 'axes': [a.to_dict() for a in self.axes], 'hard_defects': list(self.hard_defects), 'fixes': [dict(f) for f in self.fixes],
          'benchmark_refs': list(self.benchmark_refs), 'forecast': dict(self.forecast)}
def _clamp(val: float, lo: float=0.0, hi: float=100.0) -> float:
    return float(max(lo, min(hi, val)))
def _resize_work(frame_bgr: np.ndarray, target_w: int=360) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError('empty frame dimensions')
    if w == target_w:
        return frame_bgr
    return ((scale := (target_w / float(w))), (nh := max(16, int(round(h * scale)))), (interp := (cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)), cv2.resize(frame_bgr, (
      target_w, nh), interpolation=interp))[-1]
def _sample_video(video_path: Path, max_samples: int=72) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[float], float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'cannot open video: {video_path}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        _ = ((fps := (24.0 if not math.isfinite(fps) or fps <= 0.0 else fps)), (total_hint := int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)), (raw_frames := []), (stride := (max(1,
          total_hint // max(max_samples, 1)) if total_hint > max_samples * 2 else 1)), (opening_limit := int(math.ceil(fps * 2.1))), (opening_frames := []), (opening_times := []),
          (idx := 0))
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx <= opening_limit and len(opening_frames) < 52:
                _ = (opening_frames.append(_resize_work(frame)), opening_times.append(idx / fps))
            _ = raw_frames.append((idx, _resize_work(frame))) if idx % stride == 0 else None
            idx += 1
        if idx == 0 or not raw_frames:
            raise ValueError(f'video contains zero readable frames: {video_path}')
        duration_s = idx / fps
        if len(raw_frames) > max_samples:
            _ = ((picks := np.linspace(0, len(raw_frames) - 1, max_samples, dtype=int)), (raw_frames := [raw_frames[i] for i in picks]))
        return ((body_frames := [f for _, f in raw_frames]), (body_times := [i / fps for i, _ in raw_frames]), (body_frames, body_times, opening_frames, opening_times, fps,
          duration_s))[-1]
    finally:
        cap.release()
def _load_images(source: Path | Sequence[Path] | Sequence[np.ndarray]) -> tuple[list[np.ndarray], str]:
    _ = ((frames := []), (label := 'in_memory_frames'))
    if isinstance(source, Path):
        if source.is_dir():
            paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
            if not paths:
                raise ValueError(f'no readable images found in directory: {source}')
            label = str(source)
            for p in paths:
                _ = ((im := cv2.imread(str(p), cv2.IMREAD_COLOR)), frames.append(_resize_work(im)) if im is not None else None)
        elif source.is_file() and source.suffix.lower() in _IMAGE_EXTS:
            im = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError(f'cannot read image: {source}')
            _ = (frames.append(_resize_work(im)), (label := str(source)))
        else:
            raise ValueError(f'unsupported path for image loading: {source}')
    else:
        for item in source:
            if isinstance(item, np.ndarray):
                if item.ndim == 2:
                    item = cv2.cvtColor(item, cv2.COLOR_GRAY2BGR)
                frames.append(_resize_work(item))
            else:
                _ = ((p := Path(item)), (im := cv2.imread(str(p), cv2.IMREAD_COLOR)), frames.append(_resize_work(im)) if im is not None else None)
        if frames and (not isinstance(source[0], np.ndarray)):
            label = f'{len(frames)} images'
    if not frames:
        raise ValueError('no valid frames loaded for visual excellence evaluation')
    return (frames, label)
def _probe_audio_opening(video_path: Path) -> dict[str, Any]:
    ffmpeg = tool('ffmpeg')
    if not ffmpeg:
        return {'has_audio': False, 'probe': 'ffmpeg_unavailable'}
    cmd = [ffmpeg, '-v', 'info', '-nostdin', '-i', str(video_path), '-t', '6', '-af', 'ebur128=peak=true', '-f', 'null', '-']
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {'has_audio': False, 'probe': 'timeout'}
    stderr = proc.stderr or ''
    if 'Audio:' not in stderr:
        return {'has_audio': False, 'probe': 'silent_video'}
    lufs = None
    for line in stderr.splitlines():
        if 'I:' in line and 'LUFS' in line:
            parts = line.split('I:', 1)[1].strip().split()
            try:
                lufs = float(parts[0])
            except (ValueError, IndexError):
                pass
    return {'has_audio': True, 'integrated_lufs': lufs, 'probe': 'ok'}
def _eval_dynamic_range(frames: list[np.ndarray], bench: StyleBenchmark) -> tuple[AxisResult, list[dict[str, str]]]:
    _ = ((spans := []), (p05s := []), (clip_hi := []), (sat_p80s := []))
    for f in frames:
        _ = ((rgb := f[:, :, ::-1].astype(np.float32)), (y := (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2])))
        p02, p05, p98 = np.percentile(y, [2.0, 5.0, 98.0])
        _ = (spans.append(float(p98 - p02)), p05s.append(float(p05)), clip_hi.append(float(np.mean(y >= 252.0))), (hsv := cv2.cvtColor(f, cv2.COLOR_BGR2HSV)), sat_p80s.append(
          float(np.percentile(hsv[:, :, 1], 80.0))))
    _ = ((med_span := float(np.median(spans))), (med_p05 := float(np.median(p05s))), (med_clip := float(np.median(clip_hi))), (med_sat := float(np.median(sat_p80s))), (
      target_span := bench.thresholds.min_dynamic_range_luma), (span_ratio := (med_span / max(target_span, 1.0))), (span_score := _clamp(span_ratio * 92.0 + (8.0 if span_ratio >=
      1.1 else 0.0))), (black_pen := max(0.0, (med_p05 - 58.0) * 0.85)), (clip_pen := max(0.0, (med_clip - 0.06) * 240.0)), (sat_pen := max(0.0, (28.0 - med_sat) * 0.9)), (
      score := _clamp(span_score - black_pen - clip_pen - sat_pen)), (defects := []), (fixes := []))
    if med_span < target_span * 0.82 or score < 70.0:
        _ = (defects.append('FLAT_TOY_DYNAMIC_RANGE'), fixes.append({'axis': 'dynamic_range_rolloff', 'defect': 'FLAT_TOY_DYNAMIC_RANGE', 'current':
          f'luma_span={med_span:.1f}, p05={med_p05:.1f}, sat_p80={med_sat:.1f}', 'target': f'luma_span>={target_span:.1f}, p05<=55, clip_hi<=0.06', 'action':
          'Increase key-to-fill lighting contrast (' + f"{bench.lighting_profile['key_to_fill_ratio']}" + '), anchor shadow floor, and apply filmic AgX highlight rolloff.'}))
    elif med_clip > 0.14:
        _ = (defects.append('BLOWN_HIGHLIGHT_ROLLOFF'), fixes.append({'axis': 'dynamic_range_rolloff', 'defect': 'BLOWN_HIGHLIGHT_ROLLOFF', 'current':
          f'clipped_highlight_ratio={med_clip:.3f}', 'target': '<=0.06', 'action': 'Lower key light exposure or switch Cycles/grade color management to AgX with gentle '
          'highlight compression.'}))
    return (AxisResult(axis='dynamic_range_rolloff', weight=_AXIS_WEIGHTS['dynamic_range_rolloff'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects), metrics={
      'median_luma_span_p98_p02': round(med_span, 2), 'target_min_luma_span': target_span, 'median_shadow_p05': round(med_p05, 2), 'median_highlight_clip_ratio': round(med_clip,
      4), 'median_saturation_p80': round(med_sat, 2)}, defects=tuple(defects)), fixes)
def _eval_micro_contrast(frames: list[np.ndarray], bench: StyleBenchmark) -> tuple[AxisResult, list[dict[str, str]]]:
    _ = ((lap_stds := []), (local_stds := []), (hf_stds := []), (edge_p95s := []))
    for f in frames:
        _ = ((gray := cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)), (lap := cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), lap_stds.append(float(np.std(lap))), (
          blur_med := cv2.GaussianBlur(gray, (9, 9), 0)), local_stds.append(float(np.std(gray - blur_med))), (blur_fine := cv2.GaussianBlur(gray, (3, 3), 0)), hf_stds.append(
          float(np.std(gray - blur_fine))), (gx := cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)), (gy := cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)), edge_p95s.append(float(
          np.percentile(np.hypot(gx, gy), 95.0))))
    _ = ((med_lap := float(np.median(lap_stds))), (med_local := float(np.median(local_stds))), (med_hf := float(np.median(hf_stds))), (med_edge_p95 := float(np.median(edge_p95s)))
      , (acuity_ratio := (med_hf / max(med_local, 1.0))), (combined := (0.65 * med_lap + 1.35 * med_local)), (target := bench.thresholds.min_micro_contrast), (ratio := (
      combined / max(target, 1.0))), (score := _clamp(ratio * 88.0 + (12.0 if ratio >= 1.15 else 0.0))), (defects := []), (fixes := []))
    if combined < target * 0.8 or score < 70.0:
        _ = (defects.append('LOW_MICRO_CONTRAST'), fixes.append({'axis': 'micro_contrast_sharpness', 'defect': 'LOW_MICRO_CONTRAST', 'current':
          f'micro_contrast={combined:.2f} (lap_std={med_lap:.2f}, local_std={med_local:.2f})', 'target': f'>={target:.1f}', 'action':
          'Eliminate smooth plastic flat shading; add PBR surface roughness/normal micro-detail' ', crisp specular rim lighting, and optical focus acuity.'}))
    soft_blur = med_hf < 3.4 or (acuity_ratio < 0.3 and med_hf < 5.5) or med_edge_p95 < 32.0
    if soft_blur:
        _ = ((hf_pen := (max(0.0, (3.4 - med_hf) * 10.0) + max(0.0, (0.3 - acuity_ratio) * 60.0))), (score := _clamp(min(score, 64.0) - hf_pen)), defects.append(
          'SOFT_BLUR_DETAIL'), fixes.append({'axis': 'micro_contrast_sharpness', 'defect': 'SOFT_BLUR_DETAIL', 'current':
          f'hf_detail_std={med_hf:.2f}, acuity_ratio={acuity_ratio:.3f}, edge_p95={med_edge_p95:.1f}', 'target': 'hf_detail_std>=3.4, acuity_ratio>=0.30, edge_p95>=32.0',
          'action': 'Tighten Cycles pixel filter_width to 1.0 (Blackman-Harris), raise Cycles samples (>='
          '128) to prevent OIDN denoiser smearing, and apply restrained high-frequency detail s' 'harpening.'}))
    return (AxisResult(axis='micro_contrast_sharpness', weight=_AXIS_WEIGHTS['micro_contrast_sharpness'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects),
      metrics={'micro_contrast_index': round(combined, 2), 'target_min_micro_contrast': target, 'median_laplacian_std': round(med_lap, 2), 'median_local_detail_std': round(
      med_local, 2), 'median_hf_detail_std': round(med_hf, 2), 'hf_acuity_ratio': round(acuity_ratio, 3), 'median_edge_grad_p95': round(med_edge_p95, 2)}, defects=tuple(defects)),
      fixes)
def _frame_signature(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _ = ((hsv := cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)), (hist := cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)), (
      norm := float(np.linalg.norm(hist))))
    if norm > 1e-06:
        hist /= norm
    return ((tiny := cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)), (hist, tiny))[-1]
def _eval_shot_diversity(frames: list[np.ndarray], bench: StyleBenchmark, duration_s: float, input_kind: str) -> tuple[AxisResult, list[dict[str, str]]]:
    _ = ((sigs := [_frame_signature(f) for f in frames]), (clusters := []))
    for h, t in sigs:
        placed = False
        for ci, (ch, ct, cnt) in enumerate(clusters):
            _ = ((cos := float(np.dot(h, ch))), (mad := float(np.mean(np.abs(t - ct)))))
            if cos >= 0.965 and mad <= 8.5:
                _ = (clusters.__setitem__(ci, (ch, ct, cnt + 1)), (placed := True))
                break
        _ = clusters.append((h, t, 1)) if not placed else None
    _ = ((n := len(frames)), (dominant_cnt := max(c[2] for c in clusters)), (repeat_ratio := (dominant_cnt / float(max(n, 1)))), (unique_clusters := len(clusters)), (
      consec_mads := [float(np.mean(np.abs(sigs[i][1] - sigs[i - 1][1]))) for i in range(1, n)]), (stagnant_ratio := (float(np.mean([m < 0.75 for m in consec_mads])) if
      consec_mads else 0.0)), (is_short_hero := (input_kind == 'video' and duration_s <= 5.2)), (is_single_image := (input_kind == 'image_set' and n == 1)), (max_repeat := (
      0.85 if is_short_hero else bench.thresholds.max_repeat_shot_ratio)), (defects := []), (fixes := []))
    if is_single_image:
        score = 86.0
    elif is_short_hero:
        if stagnant_ratio > 0.65:
            _ = ((score := _clamp(40.0 * (1.0 - stagnant_ratio))), defects.append('FROZEN_OR_STAGNANT_HERO'), fixes.append({'axis': 'shot_diversity_anti_repeat', 'defect':
              'FROZEN_OR_STAGNANT_HERO', 'current': f'stagnant_frame_ratio={stagnant_ratio:.2f}', 'target': '<=0.25', 'action':
              'Animate camera orbit/push, volumetric light sweep, or physical fluid/particle motion' ' across the clip.'}))
        else:
            score = _clamp(92.0 - stagnant_ratio * 35.0 + min(8.0, unique_clusters * 2.0))
    else:
        if repeat_ratio <= max_repeat:
            div_score = 92.0 + min(8.0, (max_repeat - repeat_ratio) * 40.0)
        else:
            _ = ((over := (repeat_ratio - max_repeat)), (div_score := max(10.0, 86.0 - over * 130.0)))
        _ = ((stag_pen := max(0.0, (stagnant_ratio - 0.15) * 90.0)), (score := _clamp(div_score - stag_pen)))
        if repeat_ratio > max_repeat + 0.08 or stagnant_ratio > 0.45:
            _ = (defects.append('REPETITIVE_SHOT_PADDING'), fixes.append({'axis': 'shot_diversity_anti_repeat', 'defect': 'REPETITIVE_SHOT_PADDING', 'current':
              f'repeat_shot_ratio={repeat_ratio:.2f}, unique_clusters=' + f'{unique_clusters}, stagnant_ratio={stagnant_ratio:.2f}', 'target':
              f'repeat_shot_ratio<={max_repeat:.2f}, stagnant_ratio<=0.15', 'action': 'Remove repetitive filler angles and duplicate setups; vary camera scale (macro / med'
              'ium / wide), scene location, and lighting contrast between shots.'}))
    return (AxisResult(axis='shot_diversity_anti_repeat', weight=_AXIS_WEIGHTS['shot_diversity_anti_repeat'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects),
      metrics={'repeat_shot_ratio': round(repeat_ratio, 3), 'target_max_repeat_ratio': max_repeat, 'unique_visual_clusters': unique_clusters, 'stagnant_frame_ratio': round(
      stagnant_ratio, 3), 'sampled_frames': n}, defects=tuple(defects)), fixes)
def _eval_pacing_transitions(frames: list[np.ndarray], times: list[float], bench: StyleBenchmark, duration_s: float, input_kind: str) -> tuple[AxisResult, list[dict[str, str]]]:
    _ = ((sigs := [_frame_signature(f) for f in frames]), (n := len(frames)))
    if n < 2:
        return (AxisResult(axis='pacing_transition_variety', weight=_AXIS_WEIGHTS['pacing_transition_variety'], score=86.0, passed=True, metrics={'mode': 'single_image',
          'cuts_detected': 0}, defects=()), [])
    _ = ((deltas := []), (hist_dists := []))
    for i in range(1, n):
        _ = ((mad := float(np.mean(np.abs(sigs[i][1] - sigs[i - 1][1])))), (hdist := float(1.0 - float(np.dot(sigs[i][0], sigs[i - 1][0])))), deltas.append(mad),
          hist_dists.append(hdist))
    _ = ((cut_indices := [i for i in range(1, n) if deltas[i - 1] >= 18.0 or hist_dists[i - 1] >= 0.14]), (events := []))
    for idx in cut_indices:
        if events and idx <= events[-1][1] + 1:
            events[-1] = (events[-1][0], idx)
        else:
            events.append((idx, idx))
    _ = ((hard_cuts := sum((1 for a, b in events if a == b))), (gradual_events := sum((1 for a, b in events if b > a))), (dark_dips := sum((1 for a, b in events if min(float(
      np.mean(sigs[k][1])) for k in range(a, min(b + 1, n))) < 28.0))), (motion_bursts := sum(1 for d in deltas if 6.0 <= d < 18.0)), (distinct_modes := (int(hard_cuts > 0) +
      int(gradual_events > 0) + int(dark_dips > 0) + int(motion_bursts >= 2))), (defects := []), (fixes := []))
    if input_kind == 'image_set':
        _ = ((mean_delta := float(np.mean(deltas))), (score := _clamp(65.0 + min(35.0, mean_delta * 1.4))))
        if mean_delta < 5.0:
            _ = (defects.append('MONOTONE_IMAGE_SEQUENCE'), fixes.append({'axis': 'pacing_transition_variety', 'defect': 'MONOTONE_IMAGE_SEQUENCE', 'current':
              f'mean_inter_image_delta={mean_delta:.2f}', 'target': '>=10.0', 'action': 'Diversify camera framing, lighting mood, and composition across keyframes.'}))
        return (AxisResult(axis='pacing_transition_variety', weight=_AXIS_WEIGHTS['pacing_transition_variety'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not
          defects), metrics={'mode': 'image_set', 'mean_delta': round(mean_delta, 2), 'visual_shifts': len(events)}, defects=tuple(defects)), fixes)
    if duration_s <= 5.2:
        _ = ((mean_d := float(np.mean(deltas))), (score := (_clamp(55.0 + min(45.0, mean_d * 8.0)) if mean_d >= 1.2 else _clamp(mean_d * 35.0))))
        if mean_d < 1.2:
            _ = (defects.append('STATIC_SINGLE_SHOT'), fixes.append({'axis': 'pacing_transition_variety', 'defect': 'STATIC_SINGLE_SHOT', 'current':
              f'mean_motion_delta={mean_d:.2f}', 'target': '>=2.0', 'action': 'Add continuous orbital camera motion, speed ramp, or dynamic physical lighting sweep.'}))
        return (AxisResult(axis='pacing_transition_variety', weight=_AXIS_WEIGHTS['pacing_transition_variety'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not
          defects), metrics={'mode': 'short_hero_clip', 'mean_motion_delta': round(mean_d, 2), 'duration_s': round(duration_s, 2)}, defects=tuple(defects)), fixes)
    _ = ((cut_times := ([0.0] + [times[a] for a, _ in events] + [duration_s])), (shot_lens := [cut_times[i] - cut_times[i - 1] for i in range(1, len(cut_times)) if cut_times[i] -
      cut_times[i - 1] > 0.15]), (med_asl := (float(np.median(shot_lens)) if shot_lens else duration_s)))
    (asl_lo, asl_hi), pacing_cv, asl_score = (bench.thresholds.asl_range_s, float(np.std(shot_lens) / max(float(np.mean(shot_lens)), 1e-06)) if len(shot_lens) >= 3 else 0.0, 96.0)
    _ = ((asl_score := (_clamp(70.0 - (asl_lo - med_asl) * 20.0) if med_asl < asl_lo * 0.7 else _clamp(80.0 - (med_asl - asl_hi) * 14.0) if med_asl > asl_hi * 1.35 else asl_score)
      ), (variety_bonus := min(10.0, distinct_modes * 3.5)), (cv_pen := (12.0 if len(shot_lens) >= 4 and pacing_cv < 0.08 else 0.0)), (score := _clamp(asl_score - (18.0 if len(
      events) == 0 else 0.0) - cv_pen + variety_bonus * 0.4)))
    if len(events) == 0 or (med_asl > asl_hi * 1.8 and duration_s >= 8.0):
        _ = (defects.append('MONOTONE_PACING_OR_TRANSITIONS'), fixes.append({'axis': 'pacing_transition_variety', 'defect': 'MONOTONE_PACING_OR_TRANSITIONS', 'current':
          f'cuts={len(events)}, median_asl_s={med_asl:.2f}, distinct_modes={distinct_modes}', 'target': f'asl_range_s={list(bench.thresholds.asl_range_s)}' +
          ', min_distinct_transitions>=' + f'{bench.thresholds.min_distinct_transitions}', 'action':
          'Introduce deliberate multi-shot pacing within benchmark ASL range using at least 3 d'
          'istinct purposeful transition/cut patterns (beat hard cut, luma wipe, match zoom, di' 'p dark).'}))
    return (AxisResult(axis='pacing_transition_variety', weight=_AXIS_WEIGHTS['pacing_transition_variety'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects),
      metrics={'cuts_detected': len(events), 'median_asl_s': round(med_asl, 2), 'target_asl_range_s': list(bench.thresholds.asl_range_s), 'pacing_cv': round(pacing_cv, 3),
      'distinct_transition_modes': distinct_modes}, defects=tuple(defects)), fixes)
def _eval_typography_breathing(frames: list[np.ndarray], bench: StyleBenchmark, metadata: dict[str, Any] | None) -> tuple[AxisResult, list[dict[str, str]]]:
    _ = ((meta := (metadata or {})), (box_clutter_hits := 0))
    for f in frames:
        h, w = f.shape[:2]
        _ = ((roi := f[int(h * 0.62):int(h * 0.92), int(w * 0.05):int(w * 0.95)]), (gray := cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)), (row_diffs := np.abs(np.diff(gray.astype(
          np.float32), axis=0)).mean(axis=1)), (sharp_bars := int(np.sum(row_diffs > 38.0))), (edges := cv2.Canny(gray, 100, 220)), (edge_density := float(np.mean(edges > 0))))
        if sharp_bars >= 2 and edge_density > 0.16:
            box_clutter_hits += 1
    _ = ((clutter_ratio := (box_clutter_hits / float(max(len(frames), 1)))), (text_free_ratio := (float(meta['text_free_ratio']) if 'text_free_ratio' in meta else _clamp(1.0 -
      clutter_ratio, 0.0, 1.0))), (wcag := (float(meta['wcag_contrast']) if 'wcag_contrast' in meta else None)), (target_tf := bench.thresholds.min_text_free_ratio), (
      target_wcag := bench.thresholds.min_wcag_contrast), (tf_score := (96.0 if text_free_ratio >= target_tf else _clamp(text_free_ratio / max(target_tf, 0.01) * 82.0))), (
      wcag_pen := 0.0))
    _ = ((wcag_pen := (min(40.0, (target_wcag - wcag) * 12.0) if wcag is not None and wcag < target_wcag else wcag_pen)), (clutter_pen := max(0.0, clutter_ratio * 55.0)), (
      score := _clamp(tf_score - wcag_pen - clutter_pen)), (defects := []), (fixes := []))
    if text_free_ratio < target_tf - 0.1 or clutter_ratio > 0.45 or (wcag is not None and wcag < 4.5):
        _ = (defects.append('CLUTTERED_OR_CHEAP_TYPOGRAPHY'), fixes.append({'axis': 'typography_breathing_space', 'defect': 'CLUTTERED_OR_CHEAP_TYPOGRAPHY', 'current':
          f'text_free_ratio={text_free_ratio:.2f}, clutter_ratio={clutter_ratio:.2f}, wcag={wcag}', 'target': f'text_free_ratio>={target_tf:.2f}, wcag>={target_wcag:.1f}',
          'action': 'Strip heavy boxed subtitle bars and excess copy; keep >=55% pure text-free breathing' ' frames with high-contrast editorial typography.'}))
    return (AxisResult(axis='typography_breathing_space', weight=_AXIS_WEIGHTS['typography_breathing_space'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects),
      metrics={'text_free_ratio': round(text_free_ratio, 3), 'target_min_text_free_ratio': target_tf, 'cheap_box_clutter_ratio': round(clutter_ratio, 3), 'wcag_contrast': wcag,
      'target_min_wcag': target_wcag}, defects=tuple(defects)), fixes)
def _eval_opening_impact(opening_frames: list[np.ndarray], opening_times: list[float], bench: StyleBenchmark, audio_info: dict[str, Any], input_kind: str) -> tuple[AxisResult,
  list[dict[str, str]]]:
    _ = ((first_luma := float(np.mean(cv2.cvtColor(opening_frames[0], cv2.COLOR_BGR2GRAY)))), (black_open := (first_luma < 12.0)), (first_motion_s := None), (open_mads := []))
    if len(opening_frames) >= 2:
        g_prev = cv2.cvtColor(opening_frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        for i in range(1, len(opening_frames)):
            _ = ((g_cur := cv2.cvtColor(opening_frames[i], cv2.COLOR_BGR2GRAY).astype(np.float32)), (mad := float(np.mean(np.abs(g_cur - g_prev)))), open_mads.append(mad))
            if first_motion_s is None and mad >= 1.8:
                first_motion_s = opening_times[i]
            g_prev = g_cur
    _ = ((mean_open_mad := (float(np.mean(open_mads)) if open_mads else 0.0)), (defects := []), (fixes := []))
    if input_kind == 'image_set':
        score = 25.0 if black_open else 90.0
        if black_open:
            _ = (defects.append('BLACK_OPENING_FRAME'), fixes.append({'axis': 'opening_impact_av_sync', 'defect': 'BLACK_OPENING_FRAME', 'current': f'frame0_luma={first_luma:.1f}'
              , 'target': '>=25.0', 'action': 'Open immediately on the lit hero subject; eliminate black fade-in frames.'}))
        return (AxisResult(axis='opening_impact_av_sync', weight=_AXIS_WEIGHTS['opening_impact_av_sync'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects),
          metrics={'frame0_luma': round(first_luma, 2), 'mode': 'image_set'}, defects=tuple(defects)), fixes)
    score = 94.0
    if black_open:
        score -= 55.0
        defects.append('BLACK_OPENING_FRAME')
    if first_motion_s is None or first_motion_s > bench.thresholds.first_motion_s + 0.15:
        score -= 35.0
        defects.append('WEAK_OPENING_HOOK')
    elif mean_open_mad < 1.0:
        score -= 22.0
    else:
        score = min(100.0, score + min(6.0, mean_open_mad * 1.2))
    if audio_info.get('has_audio') and audio_info.get('integrated_lufs') is not None:
        lufs = float(audio_info['integrated_lufs'])
        if lufs < -34.0 or lufs > -6.0:
            score -= 12.0
    return ((score := _clamp(score)), fixes.append({'axis': 'opening_impact_av_sync', 'defect': defects[0], 'current':
      f'frame0_luma={first_luma:.1f}, first_motion_s={first_motion_s}, open_mad={mean_open_mad:.2f}', 'target':
      f'frame0_luma>=20, first_motion_s<={bench.thresholds.first_motion_s:.2f}, open_mad>=1.2', 'action': 'Trim static lead-in frames so kinetic motion starts within ' +
      f'{bench.thresholds.first_motion_s:.2f}s and anchor a ' + f"{bench.audio_profile['sub_bass_hook_s']}s acoustic hit."}) if defects else None, (AxisResult(
      axis='opening_impact_av_sync', weight=_AXIS_WEIGHTS['opening_impact_av_sync'], score=score, passed=score >= EXCELLENCE_PASS_SCORE and (not defects), metrics={'frame0_luma':
      round(first_luma, 2), 'first_motion_s': round(first_motion_s, 3) if first_motion_s is not None else None, 'target_max_first_motion_s': bench.thresholds.first_motion_s,
      'opening_motion_mad': round(mean_open_mad, 3), 'audio': audio_info}, defects=tuple(defects)), fixes))[-1]
def evaluate_visual_excellence(source: str | Path | Sequence[Path] | Sequence[np.ndarray], style_id: str, *, metadata: dict[str, Any] | None=None, with_anti_slop: bool=False,
  texts: Sequence[str]=()) -> ExcellenceReport:
    _ = ((bench := get_style_benchmark(style_id)), (audio_info := {'has_audio': False, 'probe': 'not_video'}))
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f'media source not found: {p}')
        if p.is_file() and p.suffix.lower() not in _IMAGE_EXTS:
            input_kind, (body_frames, body_times, open_frames, open_times, _fps, duration_s), audio_info, src_label = ('video', _sample_video(p), _probe_audio_opening(p), str(p))
        else:
            input_kind, (body_frames, src_label) = ('image_set', _load_images(p))
            body_times = [float(i) for i in range(len(body_frames))]
            (open_frames, open_times), duration_s = ((body_frames[:3], body_times[:3]), float(len(body_frames)))
    else:
        input_kind, (body_frames, src_label) = ('image_set', _load_images(source))
        body_times = [float(i) for i in range(len(body_frames))]
        (open_frames, open_times), duration_s = ((body_frames[:3], body_times[:3]), float(len(body_frames)))
    (a1, f1), (a2, f2), (a3, f3), (a4, f4), (a5, f5), (a6, f6) = (_eval_dynamic_range(body_frames, bench), _eval_micro_contrast(body_frames, bench), _eval_shot_diversity(
      body_frames, bench, duration_s, input_kind), _eval_pacing_transitions(body_frames, body_times, bench, duration_s, input_kind), _eval_typography_breathing(body_frames, bench,
      metadata), _eval_opening_impact(open_frames, open_times, bench, audio_info, input_kind))
    _ = ((axes := (a1, a2, a3, a4, a5, a6)), (overall := sum(a.score * a.weight for a in axes)), (hard_list := [d for a in axes for d in a.defects]), (all_fixes := list(f1 +
      f2 + f3 + f4 + f5 + f6)))
    if with_anti_slop:
        from reelforge.qa.anti_slop import audit_anti_slop
        slop_rep = audit_anti_slop(images=body_frames, texts=texts, style_id=bench.style_id)
        if slop_rep.hard_defects or slop_rep.verdict == 'FAIL_AI_SLOP':
            if slop_rep.hard_defects:
                _ = (hard_list.extend(slop_rep.hard_defects), all_fixes.extend({'axis': 'anti_slop', 'defect': fx['defect'], 'current': f'anti_slop={slop_rep.score:.1f}',
                'target': '>=80.0', 'action': fx['action']} for fx in slop_rep.fixes))
            else:
                _ = (hard_list.append('AI_SLOP_SCORE_BELOW_80'), all_fixes.append({'axis': 'anti_slop', 'defect': 'AI_SLOP_SCORE_BELOW_80', 'current':
                f'anti_slop={slop_rep.score:.1f}, warnings={list(slop_rep.warnings)}', 'target': '>=80.0', 'action':
                'Remove ALL-CAPS shouting, emoji clutter, or repetitive template phrasing flagged by ' 'anti-slop audit.'}))
            overall = min(overall, slop_rep.score)
    hard_defects = tuple(hard_list)
    if overall < bench.thresholds.min_excellence_score and (not all_fixes):
        for ax in axes:
            if ax.score < bench.thresholds.min_excellence_score:
                all_fixes.append({'axis': ax.axis, 'defect': 'BELOW_EXCELLENCE_FLOOR', 'current': f'score={ax.score:.1f}', 'target':
                f'>={bench.thresholds.min_excellence_score:.1f}', 'action': f'Refine {ax.axis} against {bench.style_id} top references before delivery.'})
    return ((verdict := ('PASS_EXCELLENCE' if overall >= bench.thresholds.min_excellence_score and (not hard_defects) else 'FAIL_TOY_QUALITY')), ExcellenceReport(
      style_id=bench.style_id, source=src_label, input_kind=input_kind, overall_score=overall, pass_threshold=bench.thresholds.min_excellence_score, verdict=verdict, axes=axes,
      hard_defects=hard_defects, fixes=tuple(all_fixes), benchmark_refs=tuple(r.ref_id for r in bench.references), forecast={'status': 'UNVERIFIED', 'note':
      'Visual excellence measures structural and photographic craft; real reach requires li' 've A/B testing.'}))[-1]
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge benchmark-style', description='Inspect same-track viral style benchmarks or run the 6-axis anti-toy-quality visual '
      'excellence gate (>= 85 pass).')), ap.add_argument('--list', action='store_true', help='list all 7 canonical style benchmarks and reference counts'), ap.add_argument(
      '--style', default='', help='style benchmark id or alias (e.g. luxury_editorial, anime_cinematic_cm, hd2d_pixel_d' 'iorama)'), ap.add_argument('--video', type=Path,
      default=None, help='path to video file to score on the 6-axis excellence gate'), ap.add_argument('--images', type=Path, default=None,
      help='path to image file or directory of frames to score'), ap.add_argument('--metadata', type=Path, default=None,
      help='optional JSON metadata with text_free_ratio / wcag_contrast'), ap.add_argument('--with-anti-slop', action='store_true',
      help='also run 5-dimension anti-AI-slop aesthetic hard gate'), ap.add_argument('--text', action='append', default=[],
      help='with --with-anti-slop: optional copy text to audit'), ap.add_argument('--json', action='store_true', dest='as_json', help='emit compact JSON output'), (
      args := ap.parse_args(argv)))
    try:
        if args.list or (not args.style and args.video is None and (args.images is None)):
            return ((benches := list_style_benchmarks()), (payload := {'total_styles': len(benches), 'total_references': sum(len(b.references) for b in benches),
              'pass_threshold': EXCELLENCE_PASS_SCORE, 'styles': [{'style_id': b.style_id, 'name': b.name, 'references': len(b.references), 'cloud_tier_priority': list(
              b.cloud_tier_priority), 'min_dynamic_range_luma': b.thresholds.min_dynamic_range_luma, 'min_micro_contrast': b.thresholds.min_micro_contrast} for b in benches]}),
              print(json.dumps(payload, ensure_ascii=False, indent=2)), 0)[-1]
        if not args.style:
            raise ValueError('--style is required unless --list is set')
        if args.video is None and args.images is None:
            return (print(json.dumps(benchmark_summary(args.style), ensure_ascii=False, indent=2)), 0)[-1]
        if args.video is not None and args.images is not None:
            raise ValueError('pass either --video or --images, not both')
        _ = ((meta := (json.loads(args.metadata.read_text(encoding='utf-8')) if args.metadata else None)), (target := (args.video if args.video is not None else args.images)))
        assert target is not None
        _ = ((report := evaluate_visual_excellence(target, args.style, metadata=meta, with_anti_slop=args.with_anti_slop, texts=args.text)), (out := report.to_dict()))
        if args.as_json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(f"[{out['verdict']}] style={out['style_id']} score=" + f"{out['overall_score']}/100 (pass>={out['pass_threshold']})")
            for ax in out['axes']:
                _ = ((mark := ('PASS' if ax['passed'] else 'FAIL')), print(f"  - {ax['axis']}: {ax['score']}/100 [{mark}]"))
            if out['fixes']:
                _ = (print('Fixes required:'), [print(f"  * [{fx['axis']}] {fx['defect']}: {fx['action']}") for fx in out['fixes']])
        return 0 if report.verdict == 'PASS_EXCELLENCE' else 2
    except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
