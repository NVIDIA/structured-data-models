{{ objname | escape | underline}}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :members:
   :show-inheritance:
{%- if objname == "PriorTransform" or objname.endswith("Explainer") %}
   :special-members: __call__
{%- endif %}
{%- if objname == "ICLModel" %}
   :inherited-members: Module
   :member-order: groupwise
{%- endif %}
