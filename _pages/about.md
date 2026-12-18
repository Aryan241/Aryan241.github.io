---
permalink: /
title: null
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

Hey there! I'm a second year Computer Science and Engineering student at Manipal Institute of Technology, Manipal, Karnataka. Machine Learning and AI in general is what I'm deeply passionate about. Currently in the process of breaking the ice and exploring as much as I can across different fields of Computer Science, cuz what's fun without a little randomness.

I'm currently a part of the Research AI subsystem at [Project MANAS](https://projectmanas.in/), the official AI and Robotics team of MAHE. A good chunk of my time here goes into exploring the world of 3D Computer Vision, particularly 3D Gaussian Splatting. Lately, I've been quite intrigued by how we can reconstruct, manipulate and compress 3D scenes, and just how much information these representations actually retain.

I also mentor 30+ juniors at Project MANAS in Machine Learning and Computer Vision. Somewhere in between reading papers, conducting discussions and going through their implementations, I end up learning quite a bit myself.

My current research interests revolve around:

- 3D Computer Vision and Reconstruction
- 3D Gaussian Splatting
- Scene Compression and Pruning
- Simultaneous Localization and Mapping (SLAM)
- Representation Learning

I'm always up for a conversation about anything interesting, technical or otherwise. Feel free to [reach out](mailto:aryanachary77@gmail.com)!

[CV](/files/Aryan_Achary_CV.pdf) · [GitHub](https://github.com/Aryan241) · [Research & Projects](/research/)

{% if site.posts.size > 0 %}
## Latest Posts

<ul>
{% for post in site.posts limit:3 %}
  <li><a href="{{ post.url | relative_url }}">{{ post.title | escape }}</a></li>
{% endfor %}
</ul>
{% endif %}

<script>
  console.log("%c🛑 WAIT A MINUTE!", "color: red; font-size: 30px; font-weight: bold;");
  console.log("%cAre you trying to steal my CSS, or did you just break something? Either way, welcome!", "font-size: 14px;");
</script>
