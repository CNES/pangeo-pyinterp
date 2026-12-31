{#- Page of a geometry: every method on a single page, grouped by purpose. -#}
{%- set groups = [
      ('Points and parts',
       ['append', 'clear', 'to_arrays', '__len__', '__bool__', '__getitem__',
        '__setitem__', '__iter__']),
      ('Predicates',
       ['intersects', 'disjoint', 'contains', 'within', 'covers', 'covered_by',
        'touches', 'crosses', 'overlaps', 'equals', '__eq__', 'relation',
        'relate']),
      ('State',
       ['is_empty', 'is_valid', 'is_simple']),
      ('Measures',
       ['area', 'length', 'perimeter', 'distance', 'bounds']),
      ('Set operations',
       ['intersection', '__and__', 'union', '__or__', 'difference', '__sub__',
        'symmetric_difference', '__xor__']),
      ('Derived geometries',
       ['envelope', 'centroid', 'convex_hull', 'buffer', 'closest_points',
        'simplify', 'densify', 'corrected', 'reversed',
        'without_duplicates']),
      ('Conversion',
       ['to_cartesian', 'to_geographic', 'to_wkt', 'to_geojson',
        '__geo_interface__']),
      ('Display', ['plot']),
   ] -%}
{%- set grouped = [] -%}
{%- for title, names in groups -%}
   {%- for name in names -%}{{ grouped.append(name) or "" }}{%- endfor -%}
{%- endfor -%}
{{ fullname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :no-members:
{% for item in attributes if not item.startswith('_') %}
   .. autoproperty:: {{ item }}
{% endfor %}
{%- for title, names in groups + [('Other methods', methods)] %}
{%- set found = [] -%}
{%- for name in names
      if name in members
      and (title != 'Other methods'
           or not (name in grouped or name.startswith('_'))) -%}
   {{ found.append(name) or "" }}
{%- endfor %}
{%- if found %}

{{ title }}
{{ '-' * title | length }}
{% for name in found %}
{%- if name == '__geo_interface__' %}
.. autoproperty:: {{ objname }}.{{ name }}
{%- else %}
.. automethod:: {{ objname }}.{{ name }}
{%- endif %}
{% endfor %}
{%- endif %}
{%- endfor %}
