const Footer = () => {
  return (
    <footer className="bg-gray-800 text-white mt-auto">
      <div className="container mx-auto px-4 py-6">
        <div className="flex flex-col md:flex-row justify-between items-center">
          <div className="mb-4 md:mb-0">
            <p className="text-sm">
              © 2024 Earthquake Predictor. Built with ML/DL models.
            </p>
          </div>
          <div className="flex space-x-4 text-sm">
            <a href="https://www.usgs.gov/" target="_blank" rel="noopener noreferrer" className="hover:text-blue-300">
              USGS
            </a>
            <a href="https://ds.iris.edu/" target="_blank" rel="noopener noreferrer" className="hover:text-blue-300">
              IRIS
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
};

export default Footer;

